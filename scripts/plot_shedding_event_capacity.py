# SPDX-License-Identifier: MIT
"""Minimum ideal firm power to limit consecutive shedding, following the event plot.

For each allowed maximum episode length L, find the smallest constant available
power C such that no remaining run of shedding exceeds L hours. Remaining shedding
is max(original shedding - C, 0), with the existing shed_noise_mw detection threshold.
This uses the WHOLE simulated year, like plot_shedding_events.py, and includes solved
years with zero shedding. Missing runs are excluded, not treated as zero.

For any original consecutive block, every window of L+1 hours must contain a covered
hour. Thus C_min(L) = max_windows(min(shedding in window) - noise, 0).
Covering an interior hour can SPLIT an event. This limits consecutive duration; it
does not necessarily eliminate the event's other shedding hours or energy deficit.
L=0 removes all detected shedding. This is ideal supply delivered at the shortfall,
with unlimited energy, no ramping or fuel restrictions and fixed original dispatch.
It is not the installed size of a particular technology or an expansion optimisation.

Plots: one step curve per weather year, plus the capacity sufficient across all
SOLVED weather years. Each integer target from zero to the longest original event
is evaluated exactly (no arbitrary MW grid). Target-hours versus minimum firm MW.
Fuel campaigns also support district heat, reported in MW of heat, not electricity.
Electricity figures also show additional MW as a percentage of the variant's
installed DK2 firm electricity capacity in its no-disruption reference network,
using the same definition as the duration spread and box plots (including battery
power, excluding wind, solar, interconnectors and V2G).

Defaults follow plotting.shedding_events / fuel_shedding_events (90 days, isolation
or -100% fuel cases); plotting.shedding_event_capacity overrides cases, duration_hours
and variant. CLI: --variant, --hours, --cases. Existing hourly boxplot caches are reused.

  python scripts/plot_shedding_event_capacity.py config/config.disruption_common.yaml config/config.interconnector_disruption.yaml

Outputs: {output_root}/{campaign}/plots/shedding_event_capacity/
  shedding_event_capacity_<label>_<kind>_<variant>_<case>_<duration>h.png / .svg
  shedding_event_capacity_<label>_<variant>.csv (year and all-solved-year requirements)
"""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.disruption_plot_helpers import (  # noqa: E402
    CONFIGS, YEAR_COLORS, case_label, duration_label, load_config, ordered_years,
)
from scripts.plot_duration_boxes import collect as collect_electricity  # noqa: E402
from scripts.plot_fuel_duration_boxes import collect as collect_fuel  # noqa: E402
from scripts.plot_duration_spread import references as capacity_references, pct_label  # noqa: E402


def consecutive_blocks(hourly, noise):
    """Split sparse hourly shedding at real timestamp gaps; reject corrupt series."""
    if hourly.empty:
        return []
    data = hourly[["snapshot", "shed_MW"]].copy()
    data["snapshot"] = pd.to_datetime(data.snapshot)
    if (data.snapshot.isna().any() or data.snapshot.duplicated().any()
            or not np.isfinite(data.shed_MW).all() or data.shed_MW.lt(0).any()):
        raise ValueError("Hourly shedding requires unique timestamps and finite nonnegative MW.")
    data = data[data.shed_MW > noise].sort_values("snapshot")
    gaps = data.snapshot.diff().dropna()
    if (gaps % pd.Timedelta(hours=1) != pd.Timedelta(0)).any():
        raise ValueError("Event-capacity analysis requires hourly snapshots.")
    groups = data.snapshot.diff().ne(pd.Timedelta(hours=1)).cumsum()
    return [g.shed_MW.to_numpy(dtype=float) for _, g in data.groupby(groups)]


def maximum_window_minima(values):
    """At index k, maximum minimum over all k-hour windows, in linear time.

    A monotone stack finds the longest window for which each observation is a
    minimum. Propagating maxima to shorter lengths supplies all window sizes.
    Index zero is unused. Equal observations are handled by popping ties.
    """
    n = len(values)
    maxima = np.zeros(n + 1)
    stack = []
    for i in range(n + 1):
        current = values[i] if i < n else -np.inf
        while stack and values[stack[-1]] >= current:
            pos = stack.pop()
            length = i - (stack[-1] if stack else -1) - 1
            maxima[length] = max(maxima[length], values[pos])
        if i < n:
            stack.append(i)
    for length in range(n - 1, 0, -1):
        maxima[length] = max(maxima[length], maxima[length + 1])
    return maxima


def capacity_requirements(blocks, targets, noise):
    if noise < 0 or not np.isfinite(noise):
        raise ValueError("Shedding threshold must be finite and nonnegative.")
    targets = np.asarray(targets)
    if not np.isfinite(targets).all() or (targets < 0).any() or (targets != np.floor(targets)).any():
        raise ValueError("Allowed episode lengths must be nonnegative integer hours.")
    longest = max(map(len, blocks), default=0)
    profile = np.zeros(longest + 1)
    for block in blocks:
        minima = maximum_window_minima(block)
        profile[:len(minima)] = np.maximum(profile[:len(minima)], minima)
    return np.array([max(0.0, profile[int(target) + 1] - noise)
                     if target < longest else 0.0 for target in targets])


def residual_metrics(blocks, capacity, noise):
    """Duration after fixed-dispatch ideal supply, with a roundoff-only tolerance."""
    longest, hours, energy = 0, 0, 0.0
    for block in blocks:
        residual = np.maximum(block - capacity, 0)
        active = residual > noise + 1e-9
        hours += int(active.sum())
        energy += float(residual[active].sum())  # consecutive hourly snapshots
        run = 0
        for value in active:
            run = run + 1 if value else 0
            longest = max(longest, run)
    return longest, hours, energy


def requirement_table(runs, hourly, case, hours, kind, noise):
    selected = runs[runs.case.eq(case) & runs.duration_hours.eq(hours)]
    blocks = {}
    for run in selected.itertuples():
        data = hourly[hourly.path.eq(run.path)]
        if "kind" in data:
            data = data[data.kind.eq(kind)]
        blocks[run.weather_year] = consecutive_blocks(data, noise)
    if not blocks:
        return pd.DataFrame()
    max_length = max((len(b) for events in blocks.values() for b in events), default=0)
    targets = np.arange(max_length + 1)
    rows = []
    profiles = {}
    for year, events in blocks.items():
        profiles[year] = capacity_requirements(events, targets, noise)
        original = max(map(len, events), default=0)
        for target, capacity in zip(targets, profiles[year]):
            longest, remaining_hours, ens = residual_metrics(events, capacity, noise)
            rows.append(dict(weather_year=year, target_max_hours=int(target),
                             minimum_capacity_MW=capacity, original_longest_hours=original,
                             remaining_longest_hours=longest, remaining_shedding_hours=remaining_hours,
                             remaining_unserved_MWh=ens))
    envelope = np.max(list(profiles.values()), axis=0)
    for target, capacity in zip(targets, envelope):
        metrics = [residual_metrics(events, capacity, noise) for events in blocks.values()]
        rows.append(dict(weather_year="all_solved_years", target_max_hours=int(target),
                         minimum_capacity_MW=capacity, original_longest_hours=max_length,
                         remaining_longest_hours=max(m[0] for m in metrics),
                         remaining_shedding_hours=sum(m[1] for m in metrics),
                         remaining_unserved_MWh=sum(m[2] for m in metrics)))
    return pd.DataFrame(rows).assign(case=case, duration_hours=hours, kind=kind,
                                    solved_weather_years=len(blocks))


def capacity_plot(table, years, colors, title, kind, firm=None, label="DK2"):
    fig, ax = plt.subplots(figsize=(9, 5.1))
    fig.set_layout_engine("none")
    has_firm_axis = kind == "electricity" and firm is not None and np.isfinite(firm) and firm > 0
    fig.subplots_adjust(left=.12, right=.86 if has_firm_axis else .98, top=.9, bottom=.29)
    for year in years:
        data = table[table.weather_year.eq(year)].sort_values("target_max_hours")
        if data.empty:
            continue
        ax.step(data.target_max_hours, data.minimum_capacity_MW, where="post",
                color=colors[year], lw=1.5, label=year)
    envelope = table[table.weather_year.eq("all_solved_years")].sort_values("target_max_hours")
    ax.step(envelope.target_max_hours, envelope.minimum_capacity_MW, where="post",
            color="#31363b", ls="--", lw=2.2, label="All solved years", zorder=5)
    ax.set_xlabel("Maximum allowed consecutive shedding (hours); 0 = no shedding")
    unit = "MW heat" if kind == "district_heat" else "MW electrical"
    ax.set_ylabel(f"Minimum additional firm capacity ({unit})")
    ax.set_title(title, fontsize=10)
    ax.set_ylim(bottom=0)
    maximum = int(table.target_max_hours.max())
    ax.set_xlim(-.15, max(1, maximum) + .15)
    if maximum <= 24:
        ax.set_xticks(range(maximum + 1))
    else:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=12))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.grid(axis="y", color="#e0e0e0", lw=.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    if has_firm_axis:
        right = ax.secondary_yaxis("right", functions=(lambda mw: mw * 100 / firm,
                                                       lambda pct: pct * firm / 100))
        right.yaxis.set_major_formatter(plt.FuncFormatter(pct_label))
        right.set_ylabel(f"% of installed {label} firm capacity\n(100 % = {firm:,.0f} MW)", fontsize=9)
    if maximum == 0:
        ax.text(.5, .5, "No shedding in solved years", transform=ax.transAxes,
                ha="center", va="center", color="#65717b")
    fig.legend(loc="lower center", bbox_to_anchor=(.54, .065), ncol=3, frameon=False, fontsize=8)
    fig.text(.5, .018, "Ideal supply at the shortfall; fixed dispatch, unlimited energy. Covered hours can split an episode.",
             ha="center", fontsize=8, color="#65717b")
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("configs", nargs="*", default=CONFIGS)
    parser.add_argument("--variant")
    parser.add_argument("--hours", nargs="+", type=int)
    parser.add_argument("--cases", nargs="+")
    args = parser.parse_args(argv)
    cfg = load_config(args.configs or CONFIGS)["disruption"]
    campaign = cfg["campaign"]
    if campaign not in ("interconnector", "fuel"):
        raise ValueError("Load an interconnector or fuel campaign config.")
    opts = cfg.get("plotting", {})
    event_opts = opts.get("fuel_shedding_events" if campaign == "fuel" else "shedding_events") or {}
    settings = {**event_opts, **(opts.get("shedding_event_capacity") or {})}
    variant = str(args.variant or settings.get("variant", cfg["default_variant"]))
    if variant not in map(str, cfg["variants"]):
        raise ValueError(f"Unknown variant: {variant}")
    durations = args.hours or settings.get("duration_hours", [2160])
    if isinstance(durations, int):
        durations = [durations]
    focus_pct = int((opts.get("fuel_duration_spread") or {}).get("focus_pct", 100))
    cases = args.cases or settings.get("cases") or (
        [f"{fuel}_{focus_pct}pct" for fuel in ("oil", "gas", "biomass")]
        if campaign == "fuel" else ["se_de_dk1"])
    region, label = opts.get("region", "DK0 0AC"), opts.get("region_label", "DK2")
    noise = float(opts.get("shed_noise_mw", .1))
    years = ordered_years(cfg)
    colors = {year: YEAR_COLORS[i % len(YEAR_COLORS)] for i, year in enumerate(years)}
    plots = Path(cfg["output_root"]) / campaign / "plots"
    directory = plots / "shedding_event_capacity"
    directory.mkdir(parents=True, exist_ok=True)
    prefix = "fuel_duration_boxes" if campaign == "fuel" else "duration_boxes"
    cache = plots / "duration_boxes" / f"{prefix}_{label}_{variant}"
    cache.parent.mkdir(parents=True, exist_ok=True)
    collect = collect_fuel if campaign == "fuel" else collect_electricity
    runs, hourly = collect(cfg, variant, region, noise, Path(f"{cache}_runs.csv"), Path(f"{cache}_hourly.csv"))
    if runs.empty:
        print(f"nothing solved yet for {variant}")
        return
    runs.to_csv(f"{cache}_runs.csv", index=False)
    hourly.to_csv(f"{cache}_hourly.csv", index=False)
    refs = capacity_references(runs.assign(variant=variant), years[0], region, noise,
                               directory / f"shedding_event_capacity_{label}_{variant}_references.csv")
    firm = refs.get(variant, (None,))[0]
    if firm is None or not np.isfinite(firm) or firm <= 0:
        print("installed firm electricity capacity unavailable; omitting percentage axis")
    tables = []
    for hours in durations:
        for case in cases:
            for kind in (["electricity", "district_heat"] if campaign == "fuel" else ["electricity"]):
                table = requirement_table(runs, hourly, case, hours, kind, noise)
                if table.empty:
                    print(f"not solved: {case}, {hours} h, {variant}")
                    continue
                table = table.assign(variant=variant, noise_threshold_MW=noise,
                                     expected_weather_years=len(years))
                if kind == "electricity":
                    table["installed_firm_capacity_MW"] = firm
                    table["minimum_capacity_pct_of_installed_firm"] = (
                        100 * table.minimum_capacity_MW / firm
                        if firm is not None and np.isfinite(firm) and firm > 0 else np.nan)
                tables.append(table)
                solved = int(table.solved_weather_years.iloc[0])
                title = (f"{case_label(case, opts.get('case_labels'))}, {duration_label(hours)}, "
                         f"{label} {kind.replace('_', ' ')}, {variant} "
                         f"[{solved}/{len(years)} weather years solved]")
                fig = capacity_plot(table, years, colors, title, kind, firm=firm, label=label)
                stem = f"shedding_event_capacity_{label}_{kind}_{variant}_{case}_{hours}h"
                for suffix in ("png", "svg"):
                    path = directory / f"{stem}.{suffix}"
                    fig.savefig(path, dpi=200, bbox_inches="tight")
                    print(f"wrote {path}")
                plt.close(fig)
    if tables:
        pd.concat(tables, ignore_index=True).to_csv(
            directory / f"shedding_event_capacity_{label}_{variant}.csv", index=False)


if __name__ == "__main__":
    main()
