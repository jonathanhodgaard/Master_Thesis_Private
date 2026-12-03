# SPDX-License-Identifier: MIT
"""Does DK2 shed electricity in a case? A case x duration table, green = no, red = yes.

Restored from commit 9a636df (the case x duration version of plot_shedding_table.py,
which now draws case x weather year for one duration); imports point at
disruption_plot_helpers.py.

Standalone (not part of the Snakemake workflow), interconnector campaign. One table per
network variant and weather year (plotting.shedding_table.weather_years, default:
disruption.default_weather_year only):
  rows    = no-outage baseline (reference) + the interconnector cases (SE, DE, DK1, pairs, all)
  columns = event durations (1 hour, 1 day, 1 week, 30 days, 90 days)
  cell    = red if DK2's electricity load shedding exceeds plotting.shed_noise_mw (default
            0.1 MW) in ANY hour of the whole simulated year, also outside the event
            (e.g. while storage refills afterwards); green otherwise; grey = not solved.
            Text: "shedding" / "no shedding" only.
A second figure per variant and weather year has only the focus case
(plotting.shedding_table.focus_case, default se_de_dk1 = all three cables out), one cell
per duration, with energy not served (MWh), peak shedding (MW) and hours with shedding,
all over the whole simulated year.
The baseline row is the same no-outage run in every column: if it is red, shedding in a
case is not (only) caused by the outage.

Reads {output_root}/base_cases/{variant}/{weather_year}/event_windows.csv and the
network_solved.nc files that exist. Run from the repository root, config files merged in
order (common file first)::

    pixi run python scripts/plot_shedding_duration_table.py config/config.disruption_common.yaml config/config.interconnector_disruption.yaml

Output: {output_root}/interconnector/plots/shedding_table/
    shedding_duration_table_<label>_<variant>_<weather year>.png
    shedding_duration_focus_<label>_<variant>_<weather year>_<focus case>.png
    shedding_duration_table_<label>.csv     one row per variant, weather year, case and duration
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pypsa

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.disruption_plot_helpers import (  # noqa: E402
    BASE, CONFIGS, case_label, duration_label, event_cells, load_config,
)
from scripts.plot_shedding_table import GREEN, GREY, RED, shedding  # noqa: E402


def table_plot(t, cases, durations, labels, title):
    """t: DataFrame indexed by (case, duration_hours) with ens_MWh, peak_MW (NaN = not solved)."""
    fig, ax = plt.subplots(figsize=(1.9 * len(durations) + 2.2, 0.62 * len(cases) + 1.4),
                           constrained_layout=True)
    for i, case in enumerate(cases):
        y = len(cases) - 1 - i
        for j, hours in enumerate(durations):
            row = t.loc[(case, hours)] if (case, hours) in t.index else None
            if row is None or pd.isna(row.ens_MWh):
                color, text = GREY, "not solved"
            elif row.shed:
                color, text = RED, "shedding"
            else:
                color, text = GREEN, "no shedding"
            ax.add_patch(plt.Rectangle((j, y), 1, 1, facecolor=color, edgecolor="white", lw=2))
            ax.text(j + 0.5, y + 0.5, text, ha="center", va="center", fontsize=7.5,
                    color="#1a1a1a" if color != GREY else "#6e6e6e")
    if cases and cases[0] == BASE:   # line between the reference row and the outage cases
        ax.axhline(len(cases) - 1, color="#1a1a1a", lw=1.2)
    ax.set_xlim(0, len(durations))
    ax.set_ylim(0, len(cases))
    ax.set_xticks([j + 0.5 for j in range(len(durations))],
                  [duration_label(h) for h in durations], fontsize=9)
    ax.set_yticks([len(cases) - 0.5 - i for i in range(len(cases))],
                  [case_label(c, labels) + (" (reference)" if c == BASE else "") for c in cases],
                  fontsize=9)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, fontsize=10)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (GREEN, RED, GREY)]
    fig.legend(handles, ["no electricity load shedding in DK2 all year",
                         "load shedding in DK2 in at least one hour of the year",
                         "not solved"],
               loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    return fig


def focus_plot(t, case, durations, labels, title):
    """One row: the focus case for every duration, with energy not served, peak shedding and
    hours with shedding over the whole year. t as in table_plot."""
    fig, ax = plt.subplots(figsize=(1.9 * len(durations) + 2.2, 2.3), constrained_layout=True)
    for j, hours in enumerate(durations):
        row = t.loc[(case, hours)] if (case, hours) in t.index else None
        if row is None or pd.isna(row.ens_MWh):
            color, text = GREY, "not solved"
        elif row.shed:
            color = RED
            text = (f"ENS {row.ens_MWh:,.0f} MWh\npeak {row.peak_MW:,.0f} MW\n"
                    f"{int(row.shedding_hours):,} h with shedding")
        else:
            color, text = GREEN, "no shedding"
        ax.add_patch(plt.Rectangle((j, 0), 1, 1, facecolor=color, edgecolor="white", lw=2))
        ax.text(j + 0.5, 0.5, text, ha="center", va="center", fontsize=8.5, linespacing=1.5,
                color="#1a1a1a" if color != GREY else "#6e6e6e")
    ax.set_xlim(0, len(durations))
    ax.set_ylim(0, 1)
    ax.set_xticks([j + 0.5 for j in range(len(durations))],
                  [duration_label(h) for h in durations], fontsize=9)
    ax.set_yticks([0.5], [case_label(case, labels)], fontsize=9)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, fontsize=10)
    fig.text(0.5, -0.02, "ENS = energy not served; all values over the whole simulated year",
             ha="center", va="top", fontsize=8, color="#555555")
    return fig


def main(*config_paths):
    cfg = load_config(config_paths or CONFIGS)["disruption"]
    if cfg["campaign"] != "interconnector":
        raise ValueError("Load config.interconnector_disruption.yaml after the common config.")
    opts = cfg.get("plotting", {})
    region, label = opts.get("region", "DK0 0AC"), opts.get("region_label", "DK2")
    noise = float(opts.get("shed_noise_mw", 0.1))
    labels = opts.get("case_labels") or {}
    table_opts = opts.get("shedding_table") or {}
    years = table_opts.get("weather_years") or [cfg["default_weather_year"]]
    focus = table_opts.get("focus_case", "se_de_dk1")
    cfg["weather_years"] = {y: cfg["weather_years"][y] for y in years}
    fig_dir = Path(cfg["output_root"]) / cfg["campaign"] / "plots" / "shedding_table"
    fig_dir.mkdir(parents=True, exist_ok=True)

    rows, base_cache = [], {}
    for cell in event_cells(cfg):
        for case, path in cell["paths"].items():
            key = (cell["variant"], cell["year"], case, cell["hours"])
            result = {"ens_MWh": float("nan"), "peak_MW": float("nan"), "shedding_hours": pd.NA}
            if case == BASE and (cell["variant"], cell["year"]) in base_cache:
                result = base_cache[(cell["variant"], cell["year"])]
            elif path.exists():
                print(f"loading {path}")
                ens, peak, hours = shedding(pypsa.Network(path), region, noise)
                result = {"ens_MWh": ens, "peak_MW": peak, "shedding_hours": hours}
                if case == BASE:
                    base_cache[(cell["variant"], cell["year"])] = result
            rows.append(dict(zip(("variant", "weather_year", "case", "duration_hours"), key),
                             event_start=cell["start"], event_end=cell["end"], **result))
    if not rows:
        print("nothing to plot")
        return
    t = pd.DataFrame(rows)
    t["shed"] = t.peak_MW > noise
    t.to_csv(fig_dir / f"shedding_duration_table_{label}.csv", index=False, float_format="%.1f")
    for (variant, year), g in t.groupby(["variant", "weather_year"], sort=False):
        cases = list(dict.fromkeys(g.case))
        durations = sorted(g.duration_hours.unique())
        fig = table_plot(g.set_index(["case", "duration_hours"]), cases, durations, labels,
                         f"Electricity load shedding in {label} over the whole year: "
                         f"{variant}, weather {year}")
        png = fig_dir / f"shedding_duration_table_{label}_{variant}_{year}.png"
        fig.savefig(png, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {png}")
        if focus not in cases:
            print(f"focus case {focus} not in {variant} {year}: no focus figure")
            continue
        fig = focus_plot(g.set_index(["case", "duration_hours"]), focus, durations, labels,
                         f"Electricity load shedding in {label} over the whole year: "
                         f"{variant}, weather {year}")
        png = fig_dir / f"shedding_duration_focus_{label}_{variant}_{year}_{focus}.png"
        fig.savefig(png, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {png}")


if __name__ == "__main__":
    main(*sys.argv[1:])
