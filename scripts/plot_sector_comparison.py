# SPDX-License-Identifier: MIT
"""Connected-dot demand-category comparison for fuel OR interconnector disruptions.

Compare 2025 and both 2035 variants. Each panel is one disruption case; rows are
model-identifiable demand categories, not mutually exclusive economic sectors.
Electricity/heat shedding cannot be allocated to EVs or individual industrial uses.
Hydrogen process-balance slack is excluded because it is not final-demand shedding.

Dots: additional unserved energy DURING THE EVENT, relative to each network's own
no-disruption baseline, in GWh. Labels also show the extra unserved share of that
baseline category's event demand. Negative differences are retained. The CSV
includes raw baseline/case shortfalls, demand, event dates and missing-data status.

Defaults: all weather years; 90 days; gas/oil/biomass -100% for fuel, complete
isolation for interconnectors. All configured network variants are compared.
Set plotting.sector_comparison.{duration_hours,cases,weather_years,shared_scale}
or use the CLI overrides below. Per-panel scales are the default, as in the mockup.

Event windows are selected independently by the campaign. Points are connected to
2025 ONLY when dates match. Otherwise the plot explicitly notes unmatched windows;
this comparison reflects each network's selected stress period, not timing held fixed.

Run from the repository root:
  python scripts/plot_sector_comparison.py config/config.disruption_common.yaml config/config.fuel_disruption.yaml
  python scripts/plot_sector_comparison.py config/config.disruption_common.yaml config/config.interconnector_disruption.yaml --cases se de se_de_dk1 --hours 2160

Outputs: {output_root}/{campaign}/plots/sector_comparison/
  sector_comparison_<label>_<weather year>_<duration>h.png / .svg
  sector_comparison_<label>_<weather year>.csv
  sector_comparison_weather_<label>_<duration>h.png / .svg
  sector_comparison_weather_<label>.csv (all selected weather years and networks)
  cache/sector_energy_<variant>_<weather year>.csv (mtime/version checked)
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
from scripts.disruption_plot_helpers import BASE, CONFIGS, case_label, load_config, ordered_years  # noqa: E402
from scripts.plot_sector_fuel_heatmap import SECTORS, TRANSPORT, collect  # noqa: E402
from scripts.plot_duration_comparison import network  # noqa: E402

CATEGORIES = [s for s in SECTORS if s != "Hydrogen processes"]
DISPLAY = {
    "Electricity (all uses)": "Electricity demand",
    "Industry": "Direct industrial fuel demand",
    TRANSPORT: "Oil-based transport demand",
    "Agriculture machinery": "Machinery oil demand",
}
MARKERS = ["o", "D", "s", "^", "v"]


def comparison_rows(runs, energy, variant, year):
    """Use each variant's baseline demand; absent demand and unsolved runs stay distinct."""
    rows = []
    if runs.empty:
        return rows
    for hours, sel in runs.groupby("hours", sort=False):
        baseline = sel[sel.case.eq(BASE)]
        if baseline.empty:
            continue
        b = baseline.iloc[0]
        window = energy[energy.start.eq(b.start) & energy.end.eq(b.end)]
        base = window[window.path.eq(b.path)].set_index("sector")
        for run in sel[sel.case.ne(BASE)].itertuples():
            case = window[window.path.eq(run.path)].set_index("sector")
            for sector in CATEGORIES:
                demand = base.at[sector, "demand_MWh"] if sector in base.index else 0.0
                base_ens = base.at[sector, "unserved_MWh"] if sector in base.index else 0.0
                case_ens = case.at[sector, "unserved_MWh"] if sector in case.index else 0.0
                status = ("baseline_missing" if not b.solved or base.empty else
                          "not_solved" if not run.solved else
                          "no_demand" if demand <= 0 else "ok")
                delta = case_ens - base_ens if status == "ok" else np.nan
                rows.append({"variant": variant, "weather_year": year,
                             "case": run.case, "duration_hours": int(hours), "sector": sector,
                             "event_start": b.start, "event_end": b.end,
                             "baseline_demand_MWh": demand if b.solved else np.nan,
                             "baseline_unserved_MWh": base_ens if b.solved else np.nan,
                             "case_unserved_MWh": case_ens if run.solved else np.nan,
                             "additional_unserved_GWh": delta / 1000,
                             "additional_unserved_pct": 100 * delta / demand if status == "ok" else np.nan,
                             "status": status})
    return rows


def amount(value):
    if value == 0:
        return "0"
    if abs(value) >= 100:
        return f"{value:,.0f}"
    if abs(value) >= 1:
        return f"{value:,.1f}"
    return f"{value:.3g}"


def share_label(value):
    if value == 0:
        return "0%"
    return f"{value:.2g}%" if abs(value) < .1 else f"{value:.1f}%"


def dot_plot(t, variants, cases, labels=None, shared_scale=False, reference="2025"):
    active = set(t.loc[t.baseline_demand_MWh.gt(0), "sector"])
    sectors = [s for s in CATEGORIES if s in active]
    if not sectors:
        return None
    ncols = min(3, len(cases))
    nrows = (len(cases) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, squeeze=False,
                             figsize=(3.1 + 4.5 * ncols, nrows * (.85 * len(sectors) + .9) + 1.15))
    fig.set_layout_engine("none")
    fig.subplots_adjust(left=2.65 / fig.get_figwidth(), right=.98, top=.92,
                        bottom=1.3 / fig.get_figheight(), wspace=.28, hspace=.35)
    offsets = dict(zip(variants, np.linspace(-.24, .24, len(variants))
                       if len(variants) > 1 else [0]))
    unmatched = False
    limits = []
    for ax, case_name in zip(axes.flat, cases):
        data = t[t.case.eq(case_name)]
        for i, sector in enumerate(sectors):
            row = data[data.sector.eq(sector)].set_index("variant")
            ref = row.loc[reference] if reference in row.index else None
            for j, variant in enumerate(variants):
                color = network(variant)[1]
                y = i + offsets[variant]
                if variant not in row.index:
                    status = "not_solved"
                    record = None
                else:
                    record = row.loc[variant]
                    status = record.status
                if status != "ok":
                    text = {"no_demand": "no demand", "not_solved": "not solved",
                            "baseline_missing": "no baseline"}[status]
                    ax.text(.98, y, text, transform=ax.get_yaxis_transform(),
                            ha="right", va="center", fontsize=7, color=color)
                    continue
                value = record.additional_unserved_GWh
                if variant != reference and ref is not None and ref.status == "ok":
                    dates_match = (record.event_start == ref.event_start
                                   and record.event_end == ref.event_end)
                    if dates_match:
                        ax.plot([ref.additional_unserved_GWh, value],
                                [i + offsets[reference], y], color="#c3c9ce", lw=1, zorder=1)
                    else:
                        unmatched = True
                ax.scatter(value, y, color=color, marker=MARKERS[j % len(MARKERS)],
                           s=30, zorder=3)
                pct = record.additional_unserved_pct
                ax.annotate(f"{amount(value)} ({share_label(pct)})", (value, y), xytext=(6, 0),
                            textcoords="offset points", va="center", fontsize=7.5, color=color)
        ax.set_title(case_label(case_name, labels), fontsize=11, pad=12)
        ax.set_yticks(range(len(sectors)), [DISPLAY.get(s, s) for s in sectors]
                      if list(axes.flat).index(ax) % ncols == 0 else [""] * len(sectors), fontsize=9)
        ax.set_ylim(len(sectors) - .55, -.55)
        ax.set_xlabel("Additional unserved energy during event (GWh)", fontsize=9, labelpad=9)
        ax.axvline(0, color="#aeb8bf", lw=.7)
        ax.grid(axis="y", color="#eceeef", lw=.7)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", labelsize=8)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        for sp in ax.spines.values():
            sp.set_visible(False)
        valid = data.loc[data.status.eq("ok"), "additional_unserved_GWh"]
        low, high = min(0, valid.min()) if len(valid) else 0, max(0, valid.max()) if len(valid) else 0
        span = high - low or 1
        limits.append((low - .08 * span, high + .5 * span))
    for ax in list(axes.flat)[len(cases):]:
        ax.set_visible(False)
    for ax, limit in zip(axes.flat, limits):
        ax.set_xlim((min(lo for lo, hi in limits), max(hi for lo, hi in limits))
                    if shared_scale else limit)
    handles = [Line2D([], [], color=network(v)[1], marker=MARKERS[j % len(MARKERS)],
                      ls="", label=network(v)[0]) for j, v in enumerate(variants)]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.57, .025),
               ncol=len(variants), frameon=False, fontsize=9)
    note = "Labels: GWh (extra unserved share of baseline demand)."
    if len(cases) > 1 and not shared_scale:
        note += " Panel-specific scales."
    if unmatched:
        note += " Unmatched event windows: points not connected."
        print("WARNING: variant-specific event windows differ; unmatched points are not connected.")
    fig.text(.02, .005, note, fontsize=8, color="#65717b", va="bottom")
    return fig


def weather_dot_plot(t, variants, cases, years, labels=None, shared_scale=False):
    """One observation per network/year: colour = network, shape = weather year.

    Deterministic year offsets keep coincident zeros visible. No connections or
    per-point labels: different selected event windows are not paired experiments.
    """
    active = set(t.loc[t.baseline_demand_MWh.gt(0), "sector"])
    sectors = [s for s in CATEGORIES if s in active]
    if not sectors:
        return None
    ncols = min(3, len(cases))
    nrows = (len(cases) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, squeeze=False,
                            figsize=(3.1 + 4.5 * ncols, nrows * (len(sectors) + .9) + 1.8))
    fig.set_layout_engine("none")
    fig.subplots_adjust(left=2.65 / fig.get_figwidth(), right=.98, top=.93,
                        bottom=1.85 / fig.get_figheight(), wspace=.28, hspace=.35)
    offsets = np.linspace(-.27, .27, len(variants)) if len(variants) > 1 else [0]
    year_offsets = np.linspace(-.065, .065, len(years)) if len(years) > 1 else [0]
    limits = []
    for panel, (ax, case) in enumerate(zip(axes.flat, cases)):
        data = t[t.case.eq(case)]
        for i, sector in enumerate(sectors):
            for j, variant in enumerate(variants):
                row = data[data.sector.eq(sector) & data.variant.eq(variant)].set_index("weather_year")
                missing, absent = 0, 0
                for k, year in enumerate(years):
                    if year not in row.index or row.loc[year, "status"] in ("not_solved", "baseline_missing"):
                        missing += 1
                        continue
                    record = row.loc[year]
                    if record.status == "no_demand":
                        absent += 1
                        continue
                    ax.scatter(record.additional_unserved_GWh, i + offsets[j] + year_offsets[k],
                               color=network(variant)[1], marker=MARKERS[k % len(MARKERS)],
                               s=28, edgecolors="white", linewidths=.4, zorder=3)
                notes = []
                if missing:
                    notes.append(f"{missing}/{len(years)} unavailable")
                if absent:
                    notes.append(f"{absent}/{len(years)} no demand")
                if notes:
                    ax.text(.99, i + offsets[j], "; ".join(notes), transform=ax.get_yaxis_transform(),
                            ha="right", va="center", fontsize=6.5, color=network(variant)[1])
        ax.set_title(case_label(case, labels), fontsize=11, pad=12)
        ax.set_yticks(range(len(sectors)), [DISPLAY.get(s, s) for s in sectors]
                     if panel % ncols == 0 else [""] * len(sectors), fontsize=9)
        ax.set_ylim(len(sectors) - .55, -.55)
        ax.set_xlabel("Additional unserved energy during event (GWh)", fontsize=9, labelpad=9)
        ax.axvline(0, color="#aeb8bf", lw=.7)
        ax.grid(axis="y", color="#eceeef", lw=.7)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        for spine in ax.spines.values():
            spine.set_visible(False)
        valid = data.loc[data.status.eq("ok"), "additional_unserved_GWh"].dropna()
        low, high = min(0, valid.min()) if len(valid) else 0, max(0, valid.max()) if len(valid) else 0
        span = high - low or 1
        limits.append((low - .08 * span, high + .18 * span))
    for ax in list(axes.flat)[len(cases):]:
        ax.set_visible(False)
    for ax, limit in zip(axes.flat, limits):
        ax.set_xlim((min(lo for lo, hi in limits), max(hi for lo, hi in limits)) if shared_scale else limit)
    networks = [Line2D([], [], color=network(v)[1], marker="o", ls="", label=network(v)[0]) for v in variants]
    weather = [Line2D([], [], color="#65717b", marker=MARKERS[k % len(MARKERS)], ls="", label=y)
               for k, y in enumerate(years)]
    fig.legend(handles=networks, loc="lower center", bbox_to_anchor=(.57, .105),
               ncol=len(variants), frameon=False, fontsize=9)
    fig.legend(handles=weather, loc="lower center", bbox_to_anchor=(.57, .05),
               ncol=min(5, len(years)), frameon=False, fontsize=8)
    note = "Each dot: one network and weather year; change from its own no-disruption baseline."
    note += " Event windows may differ; points not connected."
    if len(cases) > 1 and not shared_scale:
        note += " Panel-specific scales."
    fig.text(.02, .005, note, fontsize=7, color="#65717b", va="bottom")
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("configs", nargs="*", default=CONFIGS)
    year_selection = parser.add_mutually_exclusive_group()
    year_selection.add_argument("--year", help="Select one weather year")
    year_selection.add_argument("--all-weather-years", action="store_true", help="Use every configured weather year")
    parser.add_argument("--hours", nargs="+", type=int, help="Event durations in hours")
    parser.add_argument("--cases", nargs="+", help="Case stems, e.g. gas_100pct or se_de_dk1")
    parser.add_argument("--variants", nargs="+", help="Network variants to compare")
    parser.add_argument("--shared-scale", action="store_true", help="Same GWh scale across panels")
    args = parser.parse_args(argv)
    cfg = load_config(args.configs or CONFIGS)["disruption"]
    if cfg["campaign"] not in ("fuel", "interconnector"):
        raise ValueError("Load a fuel or interconnector campaign config.")
    plotting = cfg.get("plotting", {})
    opts = plotting.get("sector_comparison") or {}
    region, label = plotting.get("region", "DK0 0AC"), plotting.get("region_label", "DK2")
    variants = args.variants or list(map(str, cfg["variants"]))
    years = (ordered_years(cfg) if args.all_weather_years else
             [args.year] if args.year else opts.get("weather_years", ordered_years(cfg)))
    durations = args.hours or opts.get("duration_hours", [2160])
    if isinstance(durations, int):
        durations = [durations]
    cases = args.cases or opts.get("cases") or (
        ["gas_100pct", "oil_100pct", "biomass_100pct"] if cfg["campaign"] == "fuel" else ["se_de_dk1"])
    if not variants or len(set(variants)) != len(variants) or any(v not in map(str, cfg["variants"]) for v in variants):
        raise ValueError(f"Unknown or duplicate variants: {variants}")
    reference = "2025" if "2025" in variants else variants[0]
    directory = Path(cfg["output_root"]) / cfg["campaign"] / "plots" / "sector_comparison"
    (directory / "cache").mkdir(parents=True, exist_ok=True)
    all_tables = []
    for year in years:
        if year not in cfg["weather_years"]:
            raise ValueError(f"Unknown weather year: {year}")
        rows = []
        for variant in variants:
            cache = directory / "cache" / f"sector_energy_{variant}_{year}.csv"
            runs, energy = collect(cfg, variant, year, region, cache, durations=durations, cases=cases)
            if runs.empty:
                continue
            energy.to_csv(cache, index=False)
            rows.extend(comparison_rows(runs, energy, variant, year))
        if not rows:
            print(f"no sector comparison data for {year}")
            continue
        table = pd.DataFrame(rows)
        all_tables.append(table)
        table.to_csv(directory / f"sector_comparison_{label}_{year}.csv", index=False)
        for hours in durations:
            data = table[table.duration_hours.eq(hours)]
            if data.empty:
                continue
            if not set(cases).intersection(data.case):
                raise ValueError(f"No matching cases: {cases}")
            fig = dot_plot(data, variants, cases, plotting.get("case_labels"),
                           args.shared_scale or opts.get("shared_scale", False), reference)
            if fig is None:
                print(f"{year}, {hours} h: no solved baseline demand to plot")
                continue
            for suffix in ("png", "svg"):
                path = directory / f"sector_comparison_{label}_{year}_{hours}h.{suffix}"
                fig.savefig(path, dpi=200, bbox_inches="tight")
                print(f"wrote {path}")
            plt.close(fig)
    if all_tables:
        combined = pd.concat(all_tables, ignore_index=True)
        combined.to_csv(directory / f"sector_comparison_weather_{label}.csv", index=False)
        for hours in durations:
            data = combined[combined.duration_hours.eq(hours)]
            if data.empty:
                continue
            fig = weather_dot_plot(data, variants, cases, years, plotting.get("case_labels"),
                                   args.shared_scale or opts.get("shared_scale", False))
            if fig is None:
                continue
            for suffix in ("png", "svg"):
                path = directory / f"sector_comparison_weather_{label}_{hours}h.{suffix}"
                fig.savefig(path, dpi=200, bbox_inches="tight")
                print(f"wrote {path}")
            plt.close(fig)


if __name__ == "__main__":
    main()
