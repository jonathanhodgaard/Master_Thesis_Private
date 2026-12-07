# SPDX-License-Identifier: MIT
"""Compare 2025 and both 2035 networks across weather years and outage durations.

Two dot views per selected case and demand kind, using existing spread caches:
  weather_dots: rows = weather years; columns = annual ENS (GWh), peak shedding (MW),
                annual shedding hours. Network-coloured/shape-coded dots show absolute
                outcomes. Connect to 2025 only for matching event dates. Default: 90d.
  duration_dots: x = all tested durations; same three metrics. Network colours,
                 weather-year marker shapes, separate min-max range per network.
                 No lines between durations (stress windows are selected independently).

All metrics cover the WHOLE simulated year, like the existing duration-spread plots.
They are total shortfalls, not baseline-subtracted; no-outage cases can be requested
with --cases base_weather. Zero and missing results remain distinct. Linear scales
are used by default; --symlog is available for large dynamic ranges. Missing runs
are omitted from spreads and labelled in paired plots, never filled with zero.

Defaults: all configured variants/weather years/durations; isolation for IC, all
three -100% fuel cases for fuel; electricity plus district heat for fuel.
plotting.weather_comparison supports cases, focus_hours, duration_hours, symlog.

  python scripts/plot_weather_comparison.py config/config.disruption_common.yaml config/config.interconnector_disruption.yaml
  python scripts/plot_weather_comparison.py config/config.disruption_common.yaml config/config.fuel_disruption.yaml --focus-hours 720 2160

Outputs: {output_root}/{campaign}/plots/weather_comparison/ PNG, SVG and metric CSV.
"""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.disruption_plot_helpers import CONFIGS, case_label, load_config, ordered_years  # noqa: E402
from scripts.plot_duration_comparison import network  # noqa: E402
from scripts.plot_duration_spread import collect as collect_power, short_label, LINTHRESH  # noqa: E402
from scripts.plot_fuel_duration_spread import collect as collect_fuel  # noqa: E402

METRICS = [("ens_GWh", "Annual unserved energy (GWh)"),
           ("peak_MW", "Peak shortfall (MW)"),
           ("shedding_hours", "Annual hours with shedding")]
NETWORK_MARKERS = ["o", "D", "s", "^", "v"]
YEAR_MARKERS = ["o", "^", "s", "D", "v", "P", "X", "<", ">"]


def same_window(a, b):
    return (pd.notna(a.event_start) and pd.notna(a.event_end)
            and a.event_start == b.event_start and a.event_end == b.event_end)


def style_axis(ax, metric, symlog, horizontal=False):
    if symlog and metric in LINTHRESH:
        (ax.set_xscale if horizontal else ax.set_yscale)(
            "symlog", linthresh=LINTHRESH[metric], linscale=.5)
    ax.grid(axis="x" if horizontal else "y", color="#e4e8eb", lw=.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def weather_dots(data, variants, years, symlog=False):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, max(3.2, .65 * len(years) + 1.25)), sharey=True)
    fig.set_layout_engine("none")
    fig.subplots_adjust(left=.095, right=.985, top=.86, bottom=.26, wspace=.28)
    offsets = dict(zip(variants, np.linspace(-.2, .2, len(variants)) if len(variants) > 1 else [0]))
    reference = "2025" if "2025" in variants else variants[0]
    mismatch = False
    for ax, (metric, label) in zip(axes, METRICS):
        for i, year in enumerate(years):
            group = data[data.weather_year.eq(year)].set_index("variant")
            ref = group.loc[reference] if reference in group.index else None
            for j, variant in enumerate(variants):
                y, color = i + offsets[variant], network(variant)[1]
                if variant not in group.index or pd.isna(group.loc[variant, metric]):
                    ax.text(.98, y, "not solved", transform=ax.get_yaxis_transform(),
                            ha="right", va="center", fontsize=6.5, color=color)
                    continue
                row = group.loc[variant]
                if variant != reference and ref is not None and pd.notna(ref[metric]):
                    if same_window(row, ref):
                        ax.plot([ref[metric], row[metric]], [i + offsets[reference], y],
                                color="#c7cdd2", lw=1, zorder=1)
                    else:
                        mismatch = True
                ax.scatter(row[metric], y, color=color, marker=NETWORK_MARKERS[j % len(NETWORK_MARKERS)],
                           s=30, zorder=3)
                value = row[metric]
                text = f"{value:,.0f}" if metric != "ens_GWh" else f"{value:.3g}"
                ax.annotate(text, (value, y), xytext=(5, 0), textcoords="offset points",
                            fontsize=7.5, va="center", color=color)
        style_axis(ax, metric, symlog, horizontal=True)
        ax.set_xlabel(label, fontsize=9, labelpad=9)
        ax.set_ylim(len(years) - .55, -.55)
        ax.set_yticks(range(len(years)), years, fontsize=9)
        ax.tick_params(axis="y", length=0)
        high = max(0., data[metric].max()) if data[metric].notna().any() else 0.
        ax.set_xlim(-.04 * (high or 1), max(1, high * 1.35))
        ax.tick_params(axis="x", labelsize=8)
    handles = [Line2D([], [], color=network(v)[1], marker=NETWORK_MARKERS[j % len(NETWORK_MARKERS)],
                      ls="", label=network(v)[0]) for j, v in enumerate(variants)]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.55, .055),
               ncol=len(variants), frameon=False, fontsize=9)
    note = "Absolute whole-year outcomes, including the no-outage background shortfall."
    if mismatch:
        note += " Unmatched event windows: points not connected."
    fig.text(.02, .012, note, fontsize=8, color="#65717b")
    return fig, mismatch


def duration_dots(data, variants, years, durations, symlog=False):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.7))
    fig.set_layout_engine("none")
    fig.subplots_adjust(left=.07, right=.985, top=.86, bottom=.34, wspace=.3)
    offset = dict(zip(variants, np.linspace(-.22, .22, len(variants)) if len(variants) > 1 else [0]))
    for ax, (metric, label) in zip(axes, METRICS):
        for j, hours in enumerate(durations):
            for variant in variants:
                g = data[data.variant.eq(variant) & data.duration_hours.eq(hours)]
                valid = g[metric].dropna()
                if not len(valid):
                    continue
                x, color = j + offset[variant], network(variant)[1]
                ax.plot([x, x], [valid.min(), valid.max()], color=color, alpha=.25, lw=5, zorder=1)
                for k, year in enumerate(years):
                    row = g[g.weather_year.eq(year)]
                    if row.empty or pd.isna(row.iloc[0][metric]):
                        continue
                    # Deterministic year offsets keep equal-valued observations inspectable.
                    jitter = (k - (len(years) - 1) / 2) * .014
                    ax.scatter(x + jitter, row.iloc[0][metric], color=color,
                               marker=YEAR_MARKERS[k % len(YEAR_MARKERS)], s=26,
                               edgecolor="white", lw=.35, zorder=3)
        style_axis(ax, metric, symlog)
        ax.set_ylabel(label, fontsize=9)
        ax.set_xticks(range(len(durations)), [short_label(h) for h in durations], fontsize=9)
        ax.set_xlabel("Disruption duration", fontsize=9)
        ax.set_xlim(-.5, len(durations) - .5)
        ax.set_ylim(bottom=0)
    network_handles = [Line2D([], [], color=network(v)[1], marker="o", ls="", label=network(v)[0])
                       for v in variants]
    year_handles = [Line2D([], [], color="#65717b", marker=YEAR_MARKERS[k % len(YEAR_MARKERS)],
                          ls="", label=y) for k, y in enumerate(years)]
    fig.legend(handles=network_handles, loc="lower center", bbox_to_anchor=(.55, .16),
               ncol=len(variants), frameon=False, fontsize=9)
    fig.legend(handles=year_handles, loc="lower center", bbox_to_anchor=(.55, .075),
               ncol=min(5, len(years)), frameon=False, fontsize=8)
    fig.text(.02, .015, "Ranges: weather min–max separately for each network. Absolute whole-year outcomes; event dates vary by duration.",
             fontsize=8, color="#65717b")
    return fig


def save(fig, path):
    for suffix in ("png", "svg"):
        output = path.with_suffix(f".{suffix}")
        fig.savefig(output, dpi=200, bbox_inches="tight")
        print(f"wrote {output}")
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("configs", nargs="*", default=CONFIGS)
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--hours", nargs="+", type=int)
    parser.add_argument("--focus-hours", nargs="+", type=int)
    parser.add_argument("--symlog", action="store_true")
    args = parser.parse_args(argv)
    cfg = load_config(args.configs or CONFIGS)["disruption"]
    campaign = cfg["campaign"]
    if campaign not in ("interconnector", "fuel"):
        raise ValueError("Load an interconnector or fuel campaign config.")
    plotting = cfg.get("plotting", {})
    opts = plotting.get("weather_comparison") or {}
    region, label = plotting.get("region", "DK0 0AC"), plotting.get("region_label", "DK2")
    variants, years = list(map(str, cfg["variants"])), ordered_years(cfg)
    cases = args.cases or opts.get("cases") or (["se_de_dk1"] if campaign == "interconnector"
             else ["gas_100pct", "oil_100pct", "biomass_100pct"])
    focus = args.focus_hours or opts.get("focus_hours", [2160])
    if isinstance(focus, int):
        focus = [focus]
    plots = Path(cfg["output_root"]) / campaign / "plots"
    directory = plots / "weather_comparison"
    directory.mkdir(parents=True, exist_ok=True)
    cache_name = "fuel_duration_spread" if campaign == "fuel" else "duration_spread"
    cache = plots / "duration_spread" / f"{cache_name}_{label}.csv"
    cache.parent.mkdir(parents=True, exist_ok=True)
    collector = collect_fuel if campaign == "fuel" else collect_power
    table = collector(cfg, region, float(plotting.get("shed_noise_mw", .1)), cache)
    if table.empty:
        print("nothing solved yet")
        return
    table.to_csv(cache, index=False)  # preserve complete shared spread cache
    table = table.assign(ens_GWh=table.ens_MWh / 1000)
    if campaign == "interconnector":
        table["kind"] = "electricity"
    table.to_csv(directory / f"weather_comparison_{label}.csv", index=False)
    durations = args.hours or opts.get("duration_hours") or sorted(table.duration_hours.unique())
    if isinstance(durations, int):
        durations = [durations]
    for case in cases:
        for kind in table.kind.unique():
            data = table[table.case.eq(case) & table.kind.eq(kind)]
            if data.empty:
                print(f"not solved: {case}, {kind}")
                continue
            title = f"{case_label(case, plotting.get('case_labels'))}, {label} {kind.replace('_', ' ')}"
            fig = duration_dots(data, variants, years, durations, args.symlog or opts.get("symlog", False))
            fig.suptitle(title, fontsize=11, y=.98)
            save(fig, directory / f"duration_dots_{label}_{kind}_{case}.png")
            for hours in focus:
                selected = data[data.duration_hours.eq(hours)]
                if selected.empty:
                    continue
                fig, mismatch = weather_dots(selected, variants, years, args.symlog or opts.get("symlog", False))
                fig.suptitle(f"{title}, {short_label(hours)}", fontsize=11, y=.98)
                if mismatch:
                    print(f"WARNING: event windows differ across networks for {case}, {hours} h; unmatched dots not connected.")
                save(fig, directory / f"weather_dots_{label}_{kind}_{case}_{hours}h.png")


if __name__ == "__main__":
    main()
