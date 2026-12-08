"""Read-only result audit; run from Master_Thesis_Private with its environment.

Default checks read NetCDF headers and snapshot coordinates, not full dispatch
arrays. --deep additionally reads every core output value to detect NaN/corruption.
Only a new, uniquely named report directory is written. No solver is imported.
"""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timedelta, timezone
import getpass
import importlib.util
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
from uuid import uuid4

import h5py
import numpy as np
import yaml


ACTIVE = {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "SUSPENDED", "REQUEUED", "RESIZING"}
CAUSES = [
    ("gurobi_license", r"(?:licen[cs]e.*(?:offline|expir|error|invalid|fail|unavailable|not found|not valid)|offline.*licen[cs]e|no gurobi licen[cs]e|gurobi.*(?:10009|10010)|(?:WLS|token server).*(?:fail|error|unavailable|connect))"),
    ("out_of_memory", r"out.of.memory|oom.kill|exceeded.*memory|memory limit"),
    ("time_limit", r"DUE TO TIME LIMIT|TIMEOUT|time limit reached|termination.*time_limit"),
    ("infeasible", r"model is infeasible|did not solve optimally.*infeasible|termination_condition.*infeasible|infeasible or unbounded"),
    ("missing_input", r"MissingInputException|FileNotFoundError|Missing inputs;"),
    ("numerical_failure", r"numerical trouble|numerical difficulties|termination.*numeric"),
]
OUTPUTS = ("generators_t_p", "links_t_p0", "links_t_p1", "stores_t_e", "buses_t_marginal_price")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def stamp(value):
    return datetime.fromisoformat(str(value))


def decode(value):
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def expected_runs(root, campaigns):
    settings = yaml.safe_load((root / "config/config.disruption_common.yaml").read_text(encoding="utf-8-sig"))["disruption"]
    # Use the actual campaign expansion/order, so retry indices match the launcher.
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("audit_scenarios", root / "scripts/disruption_scenarios.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    output = root / settings["output_root"]
    years = list(settings["weather_years"])
    for campaign in campaigns:
        overlay = {} if campaign == "baseline" else yaml.safe_load(
            (root / f"config/config.{campaign if campaign == 'fuel' else 'interconnector'}_disruption.yaml").read_text(encoding="utf-8-sig")
        )["disruption"]
        cases = module.scenario_definitions({**settings, **overlay, "campaign": campaign})
        for vi, variant in enumerate(settings["variants"]):
            for yi, year in enumerate(years):
                for ci, (case, definition) in enumerate(cases.items()):
                    base = output / "base_cases" / str(variant) / year
                    directory = base / "base_weather" if campaign == "baseline" else output / campaign / str(variant) / year / case
                    index = vi * len(years) + yi if campaign == "baseline" else yi * len(cases) + ci
                    yield {"campaign": campaign, "variant": str(variant), "weather_year": year,
                           "case": case, "task_index": index, "duration_hours": definition.get("duration_hours", ""),
                           "directory": directory, "timing": base / "event_windows.csv",
                           "batch": "run_disruption_baselines.sbatch" if campaign == "baseline" else f"run_{campaign}_{variant}.sbatch"}


def network_check(path, task, expected_hours, deep=False):
    with h5py.File(path, "r") as network:
        times = network["snapshots_snapshot"]
        if times.shape != (expected_hours,):
            raise ValueError(f"Network has {times.shape} snapshots, expected {expected_hours}")
        values = times[:]
        units = decode(times.attrs["units"])
        unit, origin = units.split(" since ", 1)
        seconds = {"hours": 3600, "days": 86400, "minutes": 60, "seconds": 1,
                   "milliseconds": .001, "microseconds": .000001, "nanoseconds": 1e-9}[unit]
        if not np.isfinite(values).all() or not np.allclose(np.diff(values) * seconds, 3600, rtol=0, atol=1e-5):
            raise ValueError("Network snapshots are not consecutive finite hourly values")
        first = stamp(origin) + timedelta(seconds=float(values[0]) * seconds)
        last = stamp(origin) + timedelta(seconds=float(values[-1]) * seconds)
        meta = json.loads(decode(network.attrs["meta"]))
        summary = meta.get("rolling_dispatch", {}).get("summary", {})
        if summary.get("implemented_hours") != expected_hours:
            raise ValueError("Saved rolling summary does not cover the expected hours")
        for name in OUTPUTS:
            data = network[name]
            if len(data.shape) != 2 or data.shape[0] != expected_hours:
                raise ValueError(f"Wrong/missing output dimensions: {name}")
            if deep:
                for offset in range(0, expected_hours, 512):
                    if not np.isfinite(data[offset:offset + 512]).all():
                        raise ValueError(f"Nonfinite dispatch values: {name}, rows {offset}:{offset + 512}")
        if task["campaign"] != "baseline":
            event = meta.get("disruption_event", {})
            if event.get("case") != task["case"] or event.get("campaign") != task["campaign"] or event.get("duration_hours") != task["duration_hours"]:
                raise ValueError("Saved disruption identity/duration differs from the expected case")
            from_fields = [r for r in read_csv(task["timing"]) if r.get("campaign") == task["campaign"]
                           and int(r["duration_hours"]) == task["duration_hours"]]
            if len(from_fields) != 1:
                raise ValueError("Missing/duplicate selected timing window")
            window = from_fields[0]
            if window.get("variant") != task["variant"] or window.get("weather_year") != task["weather_year"]:
                raise ValueError("Timing table belongs to a different baseline")
            if any(stamp(event[k]) != stamp(window[k]) for k in ("start", "end")) or event.get("timing_metric") != window.get("timing_metric"):
                raise ValueError("Solved event uses different dates/timing metric from the current timing table")
            if stamp(event["start"]) < first or stamp(event["end"]) > last + timedelta(hours=1) or stamp(event["end"]) - stamp(event["start"]) != timedelta(hours=task["duration_hours"]):
                raise ValueError("Event bounds fall outside the network or disagree with its duration")
        return first, last


def reports_check(directory, first, last, expected_hours, campaign):
    required = ["dispatch_summary.csv", "window_summary.csv", "resource_usage.csv", "run_info.json"]
    if campaign != "baseline":
        required.append("applied_disruption.csv")
    for name in required:
        if not (directory / name).is_file() or (directory / name).stat().st_size == 0:
            raise ValueError(f"Missing/empty report: {name}")
    summary = read_csv(directory / "dispatch_summary.csv")
    if len(summary) != 1 or float(summary[0]["implemented_hours"]) != expected_hours:
        raise ValueError("Annual dispatch summary has incomplete hourly coverage")
    windows = read_csv(directory / "window_summary.csv")
    previous, count, ids = first - timedelta(hours=1), 0, set()
    for row in windows:
        begin, end = stamp(row["implemented_start"]), stamp(row["implemented_end"])
        hours = int(row["implemented_hours"])
        if row["window"] in ids or begin != previous + timedelta(hours=1) or end < begin or (end - begin).total_seconds() != 3600 * (hours - 1):
            raise ValueError("Rolling implementation windows contain a gap, overlap or duplicate")
        ids.add(row["window"])
        previous, count = end, count + hours
    if count != expected_hours or previous != last:
        raise ValueError(f"Rolling windows cover {count}/{expected_hours} hours")


def tail(path, limit=65536):
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - limit))
        return stream.read().decode("utf-8", errors="replace")


def classify(text):
    for line in reversed(text.splitlines()):
        for category, expression in CAUSES:
            if re.search(expression, line, re.I):
                # Do not publish licence credentials if an error echoes settings.
                line = re.sub(r"(?i)((?:WLSACCESSID|WLSSECRET|LICENSEID|TOKEN|PASSWORD)\s*[=:]\s*)\S+", r"\1<redacted>", line)
                return category, line.strip()[:500]
    return "unknown", ""


def batch_logs(root):
    indexed = defaultdict(dict)
    expression = re.compile(r"^(disruption_baselines|(?:fuel|interconnector)_.+)-(\d+)_(\d+)\.(err|out)$")
    for path in (root / "logs").glob("*"):
        match = expression.match(path.name)
        if match and path.is_file():
            name, job, index, _ = match.groups()
            indexed[(name, int(index))].setdefault(job, []).append(path)
    return indexed


def inspect_task(task, expected_hours, indexed_logs, deep=False):
    directory = task["directory"]
    network = directory / "network_solved.nc"
    row = {k: task[k] for k in ("campaign", "variant", "weather_year", "case", "task_index", "duration_hours", "batch")}
    row.update(directory=str(directory), result="incomplete", phase="", cause="unknown", diagnostic="", evidence="",
               network_MiB=round(network.stat().st_size / 1024**2, 2) if network.is_file() else "",
               last_completed_window="", failure_directory="", infeasibility_report="",
               slurm_job="", slurm_state="", slurm_exit_code="")
    status, info = {}, {}
    try:
        if (directory / "status.json").exists():
            status = read_json(directory / "status.json")
        if (directory / "run_info.json").exists():
            info = read_json(directory / "run_info.json")
        row.update(phase=status.get("phase", "missing"), last_completed_window=status.get("last_completed_window", ""))
        if status.get("run_id") and status.get("phase") != "complete":
            failure = directory / "failures" / status["run_id"]
            if failure.is_dir():
                row["failure_directory"] = str(failure)
                if (failure / "infeasibility.txt").is_file():
                    row["infeasibility_report"] = str(failure / "infeasibility.txt")
        if not network.is_file():
            raise ValueError("Solved network is missing")
        if status.get("phase") != "complete":
            raise ValueError(f"Latest status is {row['phase']}, not complete (an existing network may be from an earlier attempt)")
        identity = info.get("identity", {})
        if any(str(identity.get(k)) != str(task[k]) for k in ("variant", "weather_year", "case")):
            raise ValueError("run_info identity differs from expected scenario")
        first, last = network_check(network, task, expected_hours, deep)
        reports_check(directory, first, last, expected_hours, task["campaign"])
        row.update(result="complete", cause="", diagnostic="Deep output scan passed" if deep else "Network header, hourly coverage, identity and reports passed")
        return row
    except Exception as exc:
        row["diagnostic"] = f"{type(exc).__name__}: {exc}"
        row["result"] = "invalid_or_incomplete" if network.is_file() else "missing_network"

    name = "disruption_baselines" if task["campaign"] == "baseline" else f"{task['campaign']}_{task['variant']}"
    attempts = indexed_logs.get((name, task["task_index"]), {})
    latest_job = max(attempts, key=int) if attempts else ""
    row["slurm_job"] = f"{latest_job}_{task['task_index']}" if latest_job else str(info.get("slurm", {}).get("SLURM_JOB_ID") or "")
    candidates = []
    run_id = status.get("run_id")
    if run_id:
        candidates.append(directory / "failures" / run_id / "failure.txt")
    if latest_job:
        # A newer batch may fail its input/license checks before updating status.
        candidates += sorted(attempts[latest_job], key=lambda p: p.suffix != ".err")
    candidates += [directory / "dispatch.log", directory / "solver.log"]
    candidates = [p for p in candidates if p.is_file()]
    if status.get("error"):
        candidates.append(directory / "status.json")
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for path in candidates:
        if row["cause"] != "unknown":
            break
        try:
            if not path.is_file():
                continue
            # Do not diagnose current failure using logs older than this attempt.
            if (directory / "run_info.json").exists() and path.stat().st_mtime < (directory / "run_info.json").stat().st_mtime:
                continue
            text = str(status["error"]) if path.name == "status.json" else tail(path)
            category, line = classify(text)
            if category != "unknown":
                row.update(cause=category, evidence=str(path), diagnostic=row["diagnostic"] + "; " + line)
        except OSError:
            continue
    if row["cause"] == "unknown":
        row["cause"] = "validation_failed" if network.is_file() else "no_current_error_evidence"
    return row


def scheduler_states(rows):
    notes = []
    # Pending arrays may have no case directory or batch logs yet.
    try:
        queued = subprocess.run(["squeue", "--array", "--noheader", "--user", getpass.getuser(),
                                 "--format=%F|%K|%100j|%T"], capture_output=True, text=True, timeout=30, check=True)
        for line in queued.stdout.splitlines():
            parts = [p.strip() for p in line.split("|")]
            if len(parts) != 4 or not parts[1].isdigit():
                continue
            job, index, name, state = parts
            for row in rows:
                if row["result"] != "complete" and row["batch"].removeprefix("run_").removesuffix(".sbatch") == name and row["task_index"] == int(index):
                    row.update(result="active_or_pending", cause="currently_active_or_pending", slurm_job=f"{job}_{index}", slurm_state=state)
        notes.append("Live queue checked for pending/running scenarios.")
    except (OSError, subprocess.SubprocessError) as exc:
        notes.append(f"Live queue unavailable: {exc}")
    jobs = sorted({r["slurm_job"] for r in rows if r["slurm_job"]})
    if not jobs:
        return " ".join(notes + ["No batch job IDs found for incomplete cases."])
    try:
        result = subprocess.run(["sacct", "-n", "-P", "-j", ",".join(jobs),
                                 "--format=JobID%64,State%40,ExitCode,Elapsed"], capture_output=True, text=True, timeout=60, check=True)
        states = {}
        for line in result.stdout.splitlines():
            parts = line.strip().split("|")
            if len(parts) >= 4 and "." not in parts[0]:
                states[parts[0]] = parts[1:4]
        for row in rows:
            state = states.get(row["slurm_job"])
            if state:
                row.update(slurm_state=state[0], slurm_exit_code=state[1])
                state_name = state[0].split()[0].rstrip("+")
                if state_name in ACTIVE:
                    row["result"] = "active_or_pending"
                elif state_name in ("OUT_OF_MEMORY", "TIMEOUT", "CANCELLED", "NODE_FAIL", "PREEMPTED", "BOOT_FAIL"):
                    row["cause"] = "slurm_" + state_name.lower()
        return " ".join(notes + ["Slurm accounting checked for incomplete runs."])
    except (OSError, subprocess.SubprocessError) as exc:
        return " ".join(notes + [f"Slurm accounting unavailable; file diagnostics retained: {exc}"])


def main(argv=None):
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--campaign", choices=["all", "baseline", "fuel", "interconnector"], default="all")
    parser.add_argument("--expected-hours", type=int, default=8760)
    parser.add_argument("--deep", action="store_true", help="Read all core dispatch arrays (much more disk I/O)")
    parser.add_argument("--sacct", action="store_true", help="Consult Slurm accounting for incomplete cases")
    parser.add_argument("--concurrency", type=int, default=8, help="Throttle in suggested retry commands only")
    args = parser.parse_args(argv)
    if args.expected_hours < 1 or args.concurrency < 1:
        parser.error("Expected hours and concurrency must be positive")
    root = args.project_root.resolve()
    campaigns = ["baseline", "interconnector", "fuel"] if args.campaign == "all" else [args.campaign]
    tasks = list(expected_runs(root, campaigns))
    logs = batch_logs(root)
    rows = []
    for i, task in enumerate(tasks, 1):
        try:
            row = inspect_task(task, args.expected_hours, logs, args.deep)
        except OSError as exc:
            row = {k: task[k] for k in ("campaign", "variant", "weather_year", "case", "task_index", "batch")}
            row.update(result="inspection_error", cause="file_access_error", diagnostic=str(exc), directory=str(task["directory"]), slurm_job="")
        rows.append(row)
        if i % 100 == 0 or i == len(tasks):
            print(f"Checked {i}/{len(tasks)} runs", flush=True)
    accounting = scheduler_states(rows) if args.sacct else "Slurm accounting not requested; incomplete runs may still be active."
    common = yaml.safe_load((root / "config/config.disruption_common.yaml").read_text(encoding="utf-8-sig"))["disruption"]
    destination = root / common["output_root"] / "audit" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8])
    destination.mkdir(parents=True, exist_ok=False)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    for name, selected in (("audit.csv", rows), ("needs_attention.csv", [r for r in rows if r["result"] != "complete"])):
        with (destination / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(selected)
    lines = [f"Checked {len(rows)} expected runs", "Verification: " + ("deep dispatch scan" if args.deep else "header + hourly coverage; full dispatch payload NOT scanned"), accounting, ""]
    for campaign in campaigns:
        for variant in common["variants"]:
            selected = [r for r in rows if r["campaign"] == campaign and r["variant"] == str(variant)]
            counts = Counter(r["result"] for r in selected)
            lines.append(f"{campaign:15} {str(variant):15}: " + ", ".join(f"{key}={value}" for key, value in sorted(counts.items())) + f" / {len(selected)}")
    lines += ["", "Likely causes for runs needing attention:"]
    lines += [f"  {key}: {value}" for key, value in Counter(r.get("cause", "unknown") for r in rows if r["result"] != "complete").most_common()]
    attention = [r for r in rows if r["result"] != "complete"]
    if attention:
        lines += ["", "First 20 runs needing attention (all rows are in needs_attention.csv):"]
        for row in attention[:20]:
            lines.append(f"  {row['campaign']}/{row['variant']}/{row['weather_year']}/{row['case']}: {row['cause']} -- {row['diagnostic']}")
    if any(r.get("cause") == "gurobi_license" for r in attention):
        lines += ["", "Gurobi licence errors indicate licence/offline-token/connectivity problems, not proof of model infeasibility.",
                  "Resolve the licensing problem before reviewing/submitting the suggested retries."]
    lines += ["", "Completed runs are not diagnosed from historical failure logs.",
              "Unknown or interrupted runs need review; absence of a log does not prove they were never submitted.",
              "Retry commands are suggestions only. Review licence availability and active jobs before submitting.",
              "Existing network files with invalid/incomplete status require investigation before retrying.",
              f"Reports: {destination}"]
    (destination / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    retry = ["#!/bin/bash", "# REVIEW ONLY: the audit does not execute this file.",
             "# Normal Snakemake up-to-date checks apply; these commands do not force reruns.",
             "# Missing runs may still be pending if Slurm accounting did not identify them.",
             "# Resolve Gurobi licence errors before submitting licence-related retries.", "set -euo pipefail", "cd " + shlex.quote(str(root))]
    groups = defaultdict(list)
    for row in rows:
        if row["result"] == "missing_network":
            groups[row["batch"]].append(row["task_index"])
    for batch, indices in sorted(groups.items()):
        retry.append(f"sbatch --array={','.join(map(str, sorted(set(indices))))}%{args.concurrency} {shlex.quote(batch)}")
    (destination / "retry_commands.sh").write_text("\n".join(retry) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0  # Successful audit, even when simulations need attention.


if __name__ == "__main__":
    raise SystemExit(main())
