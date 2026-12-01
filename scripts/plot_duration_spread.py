# SPDX-License-Identifier: MIT
"""Spread of load shedding across weather years AND outage durations, per disruption case.

The duration version of plot_disruption_spread.py. Standalone (not part of the Snakemake
workflow). One figure per network variant, a grid of panels:
  rows    = peak load shedding (MW), energy not served (GWh) and hours with load shedding;
            the last two on symlog axes (1 hour to 90 day outages span orders of magnitude,
            and 0 stays visible)
  columns = the no-outage baseline (reference), then each case (SE, DE, DK1, pairs, all)
  x-axis  = outage duration (1 hour, 1 day, 1 week, 30 days, 90 days)
  marks   = one dot per weather year (reference year larger, black edge), grey min-max bar
            per duration

Electricity only, region = plotting.region (default DK2 = DK0 0AC), WHOLE simulated year
(also shedding outside the event), absolute values, hourly shedding at or below
plotting.shed_noise_mw counts as 0: the same numbers as plot_shedding_table.py.
Each weather year picks its own event windows (event_windows.csv), so one duration is a
different date in each year, and a longer outage can occasionally shed less than a
shorter one (different window); the plot shows that as it is.

Metrics are cached in the CSV below; a network is only reloaded when it is new or its file
changed. Run from the repository root, config files merged in order (common file first)::

    pixi run python scripts/plot_duration_spread.py config/config.disruption_common.yaml config/config.interconnector_disruption.yaml

Output: {output_root}/{campaign}/plots/duration_spread/
    duration_spread_<label>_<variant>.png
    duration_spread_<label>.csv     one row per variant, weather year, case and duration
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pypsa

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.disruption_plot_helpers import YEAR_COLORS, load_config  # noqa: E402
from scripts.disruption_plot_helpers import BASE, CONFIGS, case_label, event_cells  # noqa: E402
from scripts.plot_shedding_table import shedding  # noqa: E402

PANELS = [("peak_MW", "peak load shedding\n(MW)"),
          ("ens_GWh", "energy not served\n(GWh, symlog)"),
          ("shedding_hours", "hours with\nload shedding (symlog)")]
SHORT = {1: "1 h", 24: "1 d", 168: "1 w", 720: "30 d", 2160: "90 d"}
LINTHRESH = {"ens_GWh": 0.1, "shedding_hours": 1.0}   # linear below, logarithmic above
COLUMNS = ["variant", "weather_year", "case", "duration_hours", "event_start", "event_end",
           "path", "network_mtime", "ens_MWh", "peak_MW", "shedding_hours"]


def short_label(hours):
    return SHORT.get(hours, f"{hours} h")


def collect(cfg, region, noise, cache_csv):
    """-> one row per solved (variant, weather year, case, duration); the baseline row is
    repeated for every duration (one network, read once)."""
    cache = {}
    if cache_csv.exists():
        old = pd.read_csv(cache_csv, dtype={"variant": str, "weather_year": str,
                                            "network_mtime": "int64"})
        cache = {(r.path, r.network_mtime): r for r in old.itertuples()}
    rows, loaded = [], {}
    for cell in event_cells(cfg):
        for case, path in cell["paths"].items():
            if not path.exists():
                continue
            key = (str(path), path.stat().st_mtime_ns)   # integer: exact after a CSV round trip
            if key in loaded:
                ens, peak, hours = loaded[key]
            elif key in cache:
                r = cache[key]
                ens, peak, hours = r.ens_MWh, r.peak_MW, int(r.shedding_hours)
            else:
                print(f"loading {path}")
                ens, peak, hours = shedding(pypsa.Network(path), region, noise)
            loaded[key] = (ens, peak, hours)
            rows.append({"variant": cell["variant"], "weather_year": cell["year"], "case": case,
                         "duration_hours": cell["hours"], "event_start": cell["start"],
                         "event_end": cell["end"], "path": key[0], "network_mtime": key[1],
                         "ens_MWh": ens, "peak_MW": peak, "shedding_hours": hours})
    return pd.DataFrame(rows, columns=COLUMNS)


def plot_variant(t, years, cases, durations, labels, title):
    """t: rows of one variant. years: reference first. cases: BASE first."""
    colors = {y: YEAR_COLORS[i % len(YEAR_COLORS)] for i, y in enumerate(years)}
    order = sorted(years)
    offset = {y: (order.index(y) - (len(years) - 1) / 2) * 0.09 for y in years}
    xs = {h: i for i, h in enumerate(durations)}
    widths = [0.4 if c == BASE else 1.0 for c in cases]
    fig, axes = plt.subplots(len(PANELS), len(cases), figsize=(2.15 * sum(widths) + 1.5, 8.2),
                             sharey="row", squeeze=False, constrained_layout=True,
                             gridspec_kw={"width_ratios": widths})
    t = t.assign(ens_GWh=t.ens_MWh / 1e3)
    for j, case in enumerate(cases):
        sub = t[t.case == case]
        if case == BASE:   # one network per weather year: a single x position
            sub = sub.drop_duplicates(["weather_year"]).assign(duration_hours=durations[0])
            pos = {durations[0]: 0}
        else:
            pos = xs
        for i, (col, ylabel) in enumerate(PANELS):
            ax = axes[i, j]
            for h, g in sub.groupby("duration_hours"):
                x = pos[h]
                if len(g) > 1:   # min-max bar behind the dots
                    ax.plot([x, x], [g[col].min(), g[col].max()], color="#d9d9d9", lw=9,
                            solid_capstyle="butt", zorder=1)
            for k, year in enumerate(years):
                g = sub[sub.weather_year == year]
                if g.empty:
                    continue
                ref = k == 0
                ax.scatter([pos[h] + offset[year] for h in g.duration_hours], g[col],
                           s=40 if ref else 26, color=colors[year], zorder=3, clip_on=False,
                           edgecolor="#1a1a1a" if ref else "white", lw=0.7,
                           label=f"{year} (reference)" if ref else year)
            if col in LINTHRESH:
                ax.set_yscale("symlog", linthresh=LINTHRESH[col], linscale=0.5)
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"
                                                           if v >= 1 or v == 0 else f"{v:g}"))
            ax.grid(axis="y", color="#e6e6e6", lw=0.6)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if case == BASE:
                ax.set_xlim(-0.6, 0.6)
                ax.set_xticks([0], ["no\noutage"] if i == len(PANELS) - 1 else [""])
            else:
                ax.set_xlim(-0.5, len(durations) - 0.5)
                ax.set_xticks(range(len(durations)),
                              [short_label(h) for h in durations] if i == len(PANELS) - 1
                              else [""] * len(durations), fontsize=8)
            if j == 0:
                ax.set_ylabel(ylabel, fontsize=9)
        if j == len(cases) - 1:   # shared row limits from all panels' data, set once
            for i, (col, _) in enumerate(PANELS):
                top = float(t[col].max()) if len(t) else 0.0
                top = (top * 2.0 if col in LINTHRESH else top * 1.08) if top > 0 else 1.0
                axes[i, 0].set_ylim(0, max(top, 1.0))
        n_years = sub.weather_year.nunique()
        name = "no outage\n(reference)" if case == BASE else case_label(case, labels)
        axes[0, j].set_title(f"{name}\n[{n_years}/{len(years)} years]", fontsize=9)
    handles, names = [], []
    for k, y in enumerate(years):
        solved = (t.weather_year == y).any()
        handles.append(plt.Line2D([], [], marker="o", ls="", ms=7 if k == 0 else 6,
                                  color=colors[y], mec="#1a1a1a" if k == 0 else "white",
                                  alpha=1.0 if solved else 0.35))
        names.append(y + (" (reference)" if k == 0 else "") + ("" if solved else " (not solved)"))
    handles.append(plt.Line2D([], [], color="#d9d9d9", lw=6))
    names.append("min-max over weather years")
    fig.legend(handles, names, loc="outside lower center", ncol=min(len(names), 8),
               frameon=False, fontsize=8.5, title="weather year", title_fontsize=9)
    fig.suptitle(title, fontsize=10.5)
    return fig


def main(*config_paths):
    cfg = load_config(config_paths or CONFIGS)["disruption"]
    opts = cfg.get("plotting", {})
    region, label = opts.get("region", "DK0 0AC"), opts.get("region_label", "DK2")
    noise = float(opts.get("shed_noise_mw", 0.1))
    labels = opts.get("case_labels") or {}
    reference = cfg.get("default_weather_year")
    years = list(cfg["weather_years"])
    years = [reference] + [y for y in years if y != reference] if reference in years else years
    fig_dir = Path(cfg["output_root"]) / cfg["campaign"] / "plots" / "duration_spread"
    fig_dir.mkdir(parents=True, exist_ok=True)
    csv = fig_dir / f"duration_spread_{label}.csv"

    t = collect(cfg, region, noise, csv)
    if t.empty:
        print("nothing solved yet")
        return
    t.to_csv(csv, index=False)
    for variant, g in t.groupby("variant", sort=False):
        stems = list(dict.fromkeys(c for c in g.case if c != BASE))
        cases = [BASE] + stems
        durations = sorted(int(h) for h in g.duration_hours.unique())
        fig = plot_variant(g, years, cases, durations, labels,
                           f"Electricity load shedding in {label} over the whole year, by outage "
                           f"duration and weather year: {variant}")
        png = fig_dir / f"duration_spread_{label}_{variant}.png"
        fig.savefig(png, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {png}")


if __name__ == "__main__":
    main(*sys.argv[1:])
