# SPDX-License-Identifier: MIT
"""Missing capacity in the hours with load shedding: one box per case, outage duration
and weather year, in two stacked panels with a shared y-axis: the reference and the
single outages (SE, DE, DK1) on top, the combined outages (pairs, all three) below.

The duration version of the box plot in plot_disruption_spread.py. Standalone (not part
of the Snakemake workflow), one network variant (disruption.default_variant, e.g. 2025).
  x       = case groups (no-outage baseline as reference, then SE, DE, DK1, pairs, all);
            inside a case the durations 1 h, 1 d, 1 w, 30 d, 90 d; inside a duration one
            box per weather year, coloured by weather year
  box     = DK2's electricity load shedding (MW = missing capacity) over the hours WITH
            shedding in the whole simulated year: box 25-75 %, line = median, whiskers =
            min-max (top = peak missing capacity)
  x mark  = solved, but no shedding all year; nothing = not solved
  right   = the same MW as % of DK2 peak total electricity demand (highest hour of the
            year), read from the variant's no-outage network of the reference weather year,
            as in plot_duration_spread.py
Hours at or below plotting.shed_noise_mw are not shedding (same rule as the other
duration plots). Each weather year picks its own event windows (event_windows.csv).
A second figure has one panel with only the reference and plotting.duration_spread.
focus_case (default se_de_dk1 = all three cables out), like the second spread figure.

Hourly shedding is cached in the CSV below; a network is only reloaded when it is new or
its file changed. Run from the repository root, config files merged in order (common
file first)::

    pixi run python scripts/plot_duration_boxes.py config/config.disruption_common.yaml config/config.interconnector_disruption.yaml

Output: {output_root}/{campaign}/plots/duration_boxes/
    duration_boxes_<label>_<variant>.png
    duration_boxes_<label>_<variant>_<focus_case>.png    reference + focus case only
    duration_boxes_<label>_<variant>_hourly.csv   one row per hour with shedding (cache)
    duration_boxes_<label>_<variant>_runs.csv     one row per solved run (cache)
    duration_boxes_<label>_<variant>_references.csv   right-hand axis 100 % (cache)
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pypsa

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.outage_helpers import missing_demand, region_balance  # noqa: E402
from scripts.disruption_plot_helpers import YEAR_COLORS, load_config  # noqa: E402
from scripts.plot_duration_spread import DEFAULT_FOCUS, references, short_label  # noqa: E402
from scripts.disruption_plot_helpers import BASE, CONFIGS, case_label, event_cells  # noqa: E402

GROUP_WIDTH = 0.82   # share of one duration slot filled by its weather-year boxes
CASE_GAP = 1.0       # extra empty slots between case groups
RUN_COLS = ["weather_year", "case", "duration_hours", "path", "network_mtime"]
HOURLY_COLS = ["path", "network_mtime", "snapshot", "shed_MW"]


def collect(cfg, variant, region, noise, runs_csv, hourly_csv):
    """-> (runs: one row per solved weather year, case and duration; hourly: shed_MW per
    hour with shedding, keyed by path). The baseline is one network for all durations."""
    old_runs = (pd.read_csv(runs_csv, dtype={"weather_year": str, "network_mtime": "int64"})
                if runs_csv.exists() else pd.DataFrame(columns=RUN_COLS))
    old_hourly = (pd.read_csv(hourly_csv, dtype={"network_mtime": "int64"})
                  if hourly_csv.exists() else pd.DataFrame(columns=HOURLY_COLS))
    cached = set(zip(old_runs.path, old_runs.network_mtime))
    runs, hourly, seen = [], [], set()
    for cell in event_cells(cfg):
        if cell["variant"] != variant:
            continue
        for case, path in cell["paths"].items():
            if not path.exists():
                continue
            key = (str(path), path.stat().st_mtime_ns)   # integer: exact in a CSV
            runs.append(dict(zip(RUN_COLS, (cell["year"], case, cell["hours"]) + key)))
            if key in seen:
                continue
            seen.add(key)
            if key in cached:
                hourly.append(old_hourly[(old_hourly.path == key[0])
                                         & (old_hourly.network_mtime == key[1])])
                continue
            print(f"loading {path}")
            shed = missing_demand(region_balance(pypsa.Network(path), region, "power",
                                                 noise)).shed_MW
            shed = shed[shed > noise]
            hourly.append(pd.DataFrame({"path": key[0], "network_mtime": key[1],
                                        "snapshot": shed.index.astype(str),
                                        "shed_MW": shed.to_numpy()}))
    runs = pd.DataFrame(runs, columns=RUN_COLS)
    hourly = (pd.concat(hourly, ignore_index=True) if hourly
              else pd.DataFrame(columns=HOURLY_COLS))
    return runs, hourly[HOURLY_COLS]


def split_cases(cases):
    """Two panels: reference + single outages | combined outages. Falls back to halves
    when the case names carry no single/combined structure (e.g. fuel cases)."""
    k = 1 + sum(1 for c in cases[1:] if "_" not in c)
    if not 1 < k < len(cases):
        k = (len(cases) + 1) // 2
    return [cases[:k], cases[k:]]


def draw_panel(ax, runs, shed, cases, durations, labels, colors, offset, step):
    # x position of every (case, duration) slot; the baseline has a single slot
    slots, x = {}, 0.0
    for case in cases:
        for h in ([durations[0]] if case == BASE else durations):
            slots[(case, h)] = x
            x += 1
        x += CASE_GAP
    for case in cases:
        sub = runs[runs.case == case]
        if case == BASE:
            sub = sub.drop_duplicates("weather_year").assign(duration_hours=durations[0])
        for r in sub.itertuples():
            xb = slots[(case, r.duration_hours)] + offset[r.weather_year]
            v = shed.get(r.path, [])
            c = colors[r.weather_year]
            if len(v):
                ax.boxplot(v, positions=[xb], widths=step * 0.85, whis=(0, 100),
                           showfliers=False, patch_artist=True, zorder=2,
                           boxprops={"facecolor": c, "edgecolor": c, "alpha": 0.55, "lw": 0.8},
                           medianprops={"color": "#1a1a1a", "lw": 1.2},
                           whiskerprops={"color": c, "lw": 0.9},
                           capprops={"color": c, "lw": 0.9})
            else:   # solved without any shedding
                ax.scatter([xb], [0], marker="x", s=14, color=c, lw=1, zorder=3, clip_on=False)
    # duration ticks, case names below, separators between case groups
    ax.set_xticks(list(slots.values()),
                  ["no\noutage" if c == BASE else short_label(h) for c, h in slots],
                  fontsize=7.5)
    for case in cases:
        xs = [v for (c, _), v in slots.items() if c == case]
        name = "reference" if case == BASE else case_label(case, labels)
        ax.text((min(xs) + max(xs)) / 2, -0.13, name, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=9.5, fontweight="bold")
        if case != cases[-1]:
            ax.axvline(max(xs) + (1 + CASE_GAP) / 2, color="#9e9e9e", lw=0.8, ls=":")
    ax.set_xlim(-0.7, max(slots.values()) + 0.7)
    ax.set_ylabel("missing capacity (MW) in DK2\nin hours with load shedding (whole year)")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    return len(slots)


def add_demand_axis(ax, peak, label):
    """Right-hand axis: the same MW as % of the region's peak total electricity demand (a
    twin axis with the limits times a constant, so its ticks sit on the left values)."""
    k = 100 / peak
    tw = ax.twinx()
    lo, hi = ax.get_ylim()
    tw.set_ylim(lo * k, hi * k)
    tw.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f} %"))
    tw.set_ylabel(f"% of {label} peak total electricity demand\n(100 % = {peak:,.0f} MW)",
                  fontsize=9)
    tw.spines["top"].set_visible(False)


def box_plot(runs, hourly, years, cases, durations, labels, title, panels=None,
             peak=None, label="DK2"):
    """Stacked panels (shared y-axis), by default two: reference + single outages,
    combined outages. panels = list of case lists, one per panel (e.g. [[BASE, case]]).
    peak = the region's peak total electricity demand (MW) for a right-hand % axis, None =
    no such axis."""
    colors = {y: YEAR_COLORS[i % len(YEAR_COLORS)] for i, y in enumerate(years)}
    step = GROUP_WIDTH / len(years)
    offset = {y: (i - (len(years) - 1) / 2) * step for i, y in enumerate(years)}
    shed = {p: g.shed_MW.to_numpy() for p, g in hourly.groupby("path")}
    panels = panels or split_cases(cases)
    n_slots = [sum(1 if c == BASE else len(durations) for c in p) + CASE_GAP * (len(p) - 1)
               for p in panels]
    fig, axes = plt.subplots(len(panels), 1, squeeze=False,
                             figsize=(0.14 * len(years) * max(n_slots) + 2.5,
                                      5.25 * len(panels) + 0.6 * (len(panels) == 1)),
                             sharey=True, constrained_layout=True)
    axes = axes[:, 0]
    for ax, part, width in zip(axes, panels, n_slots):
        draw_panel(ax, runs, shed, part, durations, labels, colors, offset, step)
        # same x scale in both panels: the narrower one is left-aligned, empty on the right
        ax.set_xlim(-0.7, max(n_slots) - 1 + 0.7)
    ymax = max([float(v.max()) for v in shed.values() if len(v)] + [1.0])
    axes[0].set_ylim(0, ymax * 1.06)
    if peak and peak > 0:
        for ax in axes:
            add_demand_axis(ax, peak, label)
    solved = set(runs.weather_year)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=colors[y], alpha=0.55 if y in solved
                             else 0.15, edgecolor=colors[y]) for y in years]
    names = [y + (" (reference)" if i == 0 else "") + ("" if y in solved else " (not solved)")
             for i, y in enumerate(years)]
    handles.append(plt.Line2D([], [], marker="x", ls="", color="#4d4d4d"))
    names.append("solved, no shedding")
    narrow = max(n_slots) < 4 * len(durations)   # one-case figure: legend in rows of 3
    fig.legend(handles, names, loc="outside upper center",
               ncol=min(len(names), 3) if narrow else len(names), frameon=False,
               fontsize=8.5, title="weather year   (box 25-75 %, line median, whiskers min-max)",
               title_fontsize=9)
    axes[0].set_title(title, fontsize=10.5, pad=10)
    if len(panels) > 1:   # room for the case names under the top panel
        fig.get_layout_engine().set(h_pad=0.25)
    return fig


def main(*config_paths):
    cfg = load_config(config_paths or CONFIGS)["disruption"]
    opts = cfg.get("plotting", {})
    region, label = opts.get("region", "DK0 0AC"), opts.get("region_label", "DK2")
    noise = float(opts.get("shed_noise_mw", 0.1))
    labels = opts.get("case_labels") or {}
    variant = str(cfg["default_variant"])
    reference = cfg.get("default_weather_year")
    years = list(cfg["weather_years"])
    years = [reference] + [y for y in years if y != reference] if reference in years else years
    fig_dir = Path(cfg["output_root"]) / cfg["campaign"] / "plots" / "duration_boxes"
    fig_dir.mkdir(parents=True, exist_ok=True)
    stem = fig_dir / f"duration_boxes_{label}_{variant}"
    runs_csv, hourly_csv = Path(f"{stem}_runs.csv"), Path(f"{stem}_hourly.csv")

    runs, hourly = collect(cfg, variant, region, noise, runs_csv, hourly_csv)
    if runs.empty:
        print(f"nothing solved yet for {variant}")
        return
    runs.to_csv(runs_csv, index=False)
    hourly.to_csv(hourly_csv, index=False)
    cases = [BASE] + list(dict.fromkeys(c for c in runs.case if c != BASE))
    durations = sorted(int(h) for h in runs.duration_hours.unique())
    title = (f"Missing capacity in {label} in the hours with load shedding, by case, "
             f"outage duration and weather year: {variant}")
    # same focus case as the second duration_spread figure (default: all three cables out)
    focus = str((opts.get("duration_spread") or {}).get("focus_case", DEFAULT_FOCUS))
    figures = [(None, "")]
    if focus in cases:
        figures.append(([[BASE, focus]], f"_{focus}"))
    # peak total demand of the variant's no-outage network (reference year), as in duration_spread
    refs = references(runs.assign(variant=variant), reference, region, noise,
                      Path(f"{stem}_references.csv"))
    peak = refs[variant][3] if variant in refs else None
    for panels, suffix in figures:
        fig = box_plot(runs, hourly, years, cases, durations, labels, title, panels=panels,
                       peak=peak, label=label)
        png = Path(f"{stem}{suffix}.png")
        fig.savefig(png, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {png}")


if __name__ == "__main__":
    main(*sys.argv[1:])
