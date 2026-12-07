# SPDX-License-Identifier: MIT
"""Compare fuel-shortage shedding across networks, durations and weather years.

Rows: peak MW, annual ENS GWh, annual shedding hours. Columns: baseline and
fuel cases. Network colours and weather-year shapes show every solved observation;
min-max ranges are calculated separately for each network. Missing runs are omitted,
never converted to zero. Outcomes are absolute over the whole simulated year.

Uses the fuel_duration_spread metric cache. Writes electricity and urban-central
district-heat figures, all fuel cases plus a focus view of 100% cuts, each on linear
and symlog scales. Different durations/networks may have different event windows.

  python scripts/plot_fuel_duration_comparison.py config/config.disruption_common.yaml config/config.fuel_disruption.yaml

Output: {output_root}/fuel/plots/duration_comparison/
  fuel_duration_comparison_<label>_<kind>[_<pct>pct][_linear].png / .svg
  fuel_duration_comparison_<label>.csv
"""
import gc
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.disruption_plot_helpers import BASE, case_label, load_config, ordered_years  # noqa: E402
from scripts.plot_duration_comparison import network  # noqa: E402
from scripts.plot_fuel_duration_spread import (  # noqa: E402
    CONFIGS, KINDS, LINTHRESH, PANELS, collect, panel_labels, short_label,
)
from scripts.plot_weather_comparison import YEAR_MARKERS, duration_legend  # noqa: E402


def comparison_plot(table, kind, variants, years, cases, durations, labels=None, log=False, label="DK2"):
    widths = [.5 if case == BASE else 1 for case in cases]
    fig, axes = plt.subplots(3, len(cases), squeeze=False, sharey="row",
                             figsize=(2.7 * sum(widths) + 1.5, 8.5),
                             gridspec_kw={"width_ratios": widths})
    fig.set_layout_engine("none")
    fig.subplots_adjust(left=.8 / fig.get_figwidth(), right=.985, top=.88,
                        bottom=.24, wspace=.17, hspace=.23)
    data = table.assign(ens_GWh=table.ens_MWh / 1000)
    offsets = np.linspace(-.24, .24, len(variants)) if len(variants) > 1 else [0]
    jitter = np.linspace(-.035, .035, len(years)) if len(years) > 1 else [0]
    positions = {h: i for i, h in enumerate(durations)}
    ylabels = panel_labels(kind, log)
    for col, case in enumerate(cases):
        selected = data[data.case.eq(case)]
        if case == BASE:
            selected = selected.drop_duplicates(["variant", "weather_year"]).assign(duration_hours=durations[0])
        for row, metric in enumerate(PANELS):
            ax = axes[row, col]
            for j, variant in enumerate(variants):
                subset = selected[selected.variant.eq(variant)]
                color = network(variant)[1]
                for hours, group in subset.groupby("duration_hours", sort=False):
                    x = (0 if case == BASE else positions[hours]) + offsets[j]
                    valid = group[metric].dropna()
                    if len(valid):
                        ax.plot([x, x], [valid.min(), valid.max()], color=color,
                                alpha=.25, lw=5, solid_capstyle="butt", zorder=1)
                    for k, year in enumerate(years):
                        point = group[group.weather_year.eq(year)]
                        if point.empty or point[metric].isna().all():
                            continue
                        ax.scatter(x + jitter[k], point[metric].iloc[0], color=color,
                                   marker=YEAR_MARKERS[k % len(YEAR_MARKERS)], s=22,
                                   edgecolors="white", linewidths=.35, zorder=3)
            if log and metric in LINTHRESH:
                ax.set_yscale("symlog", linthresh=LINTHRESH[metric], linscale=.5)
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 or v == 0 else f"{v:g}"))
            ax.grid(axis="y", color="#e6e6e6", lw=.6)
            ax.set_axisbelow(True)
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)
            ax.tick_params(axis="both", labelsize=8)
            last = row == len(PANELS) - 1
            if case == BASE:
                ax.set_xlim(-.5, .5)
                ax.set_xticks([0], ["no fuel\ncut"] if last else [""])
            else:
                ax.set_xlim(-.5, len(durations) - .5)
                ax.set_xticks(range(len(durations)), [short_label(h) for h in durations] if last else [""] * len(durations))
                if last:
                    ax.set_xlabel("Disruption duration", fontsize=8)
            if col == 0:
                ax.set_ylabel(ylabels[metric], fontsize=9)
            if selected[metric].notna().sum() == 0:
                ax.text(.5, .5, "Not solved", transform=ax.transAxes, ha="center", fontsize=8, color="#65717b")
        axes[0, col].set_title("No fuel cut" if case == BASE else case_label(case, labels), fontsize=10)
    for row, metric in enumerate(PANELS):
        values = data.loc[data.case.isin(cases), metric].dropna()
        top = float(values.max()) if len(values) else 0
        axes[row, 0].set_ylim(0, max(1, top * (2 if log and metric in LINTHRESH else 1.08)))
    duration_legend(fig, variants, years, .12, .065)
    fig.suptitle(f"{KINDS[kind][2]} in {label}: fuel shortages, networks compared", fontsize=11, y=.98)
    fig.text(.02, .014, "Absolute whole-year outcomes. Ranges: weather min–max separately for each network. Missing runs omitted; event windows may differ.",
             fontsize=8, color="#65717b")
    return fig


def main(*config_paths):
    cfg = load_config(config_paths or CONFIGS)["disruption"]
    if cfg["campaign"] != "fuel":
        raise ValueError("Load config.fuel_disruption.yaml after the common config.")
    opts = cfg.get("plotting", {})
    region, label = opts.get("region", "DK0 0AC"), opts.get("region_label", "DK2")
    plots = Path(cfg["output_root"]) / "fuel" / "plots"
    cache = plots / "duration_spread" / f"fuel_duration_spread_{label}.csv"
    cache.parent.mkdir(parents=True, exist_ok=True)
    directory = plots / "duration_comparison"
    directory.mkdir(parents=True, exist_ok=True)
    table = collect(cfg, region, float(opts.get("shed_noise_mw", .1)), cache)
    if table.empty:
        print("nothing solved yet")
        return
    table.to_csv(cache, index=False)
    table.to_csv(directory / f"fuel_duration_comparison_{label}.csv", index=False)
    variants, years = list(map(str, cfg["variants"])), ordered_years(cfg)
    focus_pct = int((opts.get("fuel_duration_spread") or {}).get("focus_pct", 100))
    durations = sorted(int(h) for h in table.duration_hours.unique())
    for kind in KINDS:
        data = table[table.kind.eq(kind)]
        if data.empty:
            continue
        stems = list(dict.fromkeys(c for c in data.case if c != BASE))
        focus = [c for c in stems if c.endswith(f"_{focus_pct}pct")]
        views = [([BASE] + stems, "")]
        if focus:
            views.append(([BASE] + focus, f"_{focus_pct}pct"))
        for cases, suffix in views:
            for log in (True, False):
                fig = comparison_plot(data, kind, variants, years, cases, durations,
                                      opts.get("case_labels"), log, label)
                stem = f"fuel_duration_comparison_{label}_{kind}{suffix}{'' if log else '_linear'}"
                for ext in ("png", "svg"):
                    path = directory / f"{stem}.{ext}"
                    fig.savefig(path, dpi=200, bbox_inches="tight")
                    print(f"wrote {path}")
                plt.close(fig)
                del fig
                gc.collect()


if __name__ == "__main__":
    main(*sys.argv[1:])
