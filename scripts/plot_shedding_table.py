# SPDX-License-Identifier: MIT
"""Does DK2 shed electricity in a case? A case x weather-year table for the 3-month
outages, green = no, red = yes.

Standalone (not part of the Snakemake workflow), interconnector campaign, one outage
duration (plotting.shedding_table.duration_hours, default 2160 h = 90 days). One table
per network variant:
  rows    = no-outage baseline (reference) + the interconnector cases (SE, DE, DK1, pairs, all)
  columns = weather years (reference year first)
  cell    = red if DK2's electricity load shedding exceeds plotting.shed_noise_mw (default
            0.1 MW) in ANY hour of the whole simulated year, also outside the event
            (e.g. while storage refills afterwards); green otherwise; grey = not solved.
            Text: energy not served (MWh) and peak shedding (MW) over the year.
If the baseline row is red for a weather year, shedding in that column is not (only)
caused by the outage. Each weather year has its own 90-day event window
(event_windows.csv); the header shows its dates.

Reads {output_root}/base_cases/{variant}/{weather_year}/event_windows.csv and the
network_solved.nc files that exist. Run from the repository root, config files merged in
order (common file first)::

    python scripts/plot_shedding_table.py config/config.disruption_common.yaml config/config.interconnector_disruption.yaml

Output: {output_root}/interconnector/plots/shedding_table/
    shedding_table_<label>_<variant>_<hours>h.png
    shedding_table_<label>_<hours>h.csv     one row per variant, weather year and case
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
    BASE, CONFIGS, case_label, duration_label, event_cells, load_config, ordered_years,
)
from scripts.outage_helpers import missing_demand, region_balance  # noqa: E402

GREEN, RED, GREY = "#7fc97f", "#e8636b", "#e6e6e6"
DEFAULT_HOURS = 2160


def shedding(n, region, noise):
    """-> (energy not served MWh, peak MW, hours with shedding) of the region's electricity
    over every snapshot of the network (the whole simulated year)."""
    shed = missing_demand(region_balance(n, region, "power", noise)).shed_MW
    weights = n.snapshot_weightings.generators.reindex(shed.index).fillna(1.0)
    return float((shed * weights).sum()), float(shed.max()), int((shed > noise).sum())


def table_plot(t, cases, years, windows, labels, title):
    """t: DataFrame indexed by (case, weather_year) with ens_MWh, peak_MW, shed
    (NaN = not solved). windows: {year: (start, end)} of the event."""
    fig, ax = plt.subplots(figsize=(2.0 * len(years) + 2.4, 0.62 * len(cases) + 1.7),
                           constrained_layout=True)
    for i, case in enumerate(cases):
        y = len(cases) - 1 - i
        for j, year in enumerate(years):
            row = t.loc[(case, year)] if (case, year) in t.index else None
            if row is None or pd.isna(row.ens_MWh):
                color, text = GREY, "not solved"
            elif row.shed:
                color, text = RED, f"{row.ens_MWh:,.0f} MWh\npeak {row.peak_MW:,.0f} MW"
            else:
                color, text = GREEN, "no shedding"
            ax.add_patch(plt.Rectangle((j, y), 1, 1, facecolor=color, edgecolor="white", lw=2))
            ax.text(j + 0.5, y + 0.5, text, ha="center", va="center", fontsize=7.5,
                    color="#1a1a1a" if color != GREY else "#6e6e6e")
    if cases and cases[0] == BASE:   # line between the reference row and the outage cases
        ax.axhline(len(cases) - 1, color="#1a1a1a", lw=1.2)
    ax.set_xlim(0, len(years))
    ax.set_ylim(0, len(cases))
    heads = []
    for k, year in enumerate(years):
        head = year + (" (reference)" if k == 0 else "")
        if year in windows:
            start, end = windows[year]
            head += f"\nevent {start:%d %b} – {end - pd.Timedelta(hours=1):%d %b}"
        heads.append(head)
    ax.set_xticks([j + 0.5 for j in range(len(years))], heads, fontsize=8.5)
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
                         "load shedding in DK2 (MWh not served, peak), whole year",
                         "not solved"],
               loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    return fig


def main(*config_paths):
    cfg = load_config(config_paths or CONFIGS)["disruption"]
    if cfg["campaign"] != "interconnector":
        raise ValueError("Load config.interconnector_disruption.yaml after the common config.")
    opts = cfg.get("plotting", {})
    region, label = opts.get("region", "DK0 0AC"), opts.get("region_label", "DK2")
    noise = float(opts.get("shed_noise_mw", 0.1))
    labels = opts.get("case_labels") or {}
    hours = int((opts.get("shedding_table") or {}).get("duration_hours", DEFAULT_HOURS))
    years = ordered_years(cfg)
    fig_dir = Path(cfg["output_root"]) / cfg["campaign"] / "plots" / "shedding_table"
    fig_dir.mkdir(parents=True, exist_ok=True)

    rows, windows = [], {}
    for cell in event_cells(cfg):
        if cell["hours"] != hours:
            continue
        windows[(cell["variant"], cell["year"])] = (cell["start"], cell["end"])
        for case, path in cell["paths"].items():
            result = {"ens_MWh": float("nan"), "peak_MW": float("nan"), "shedding_hours": pd.NA}
            if path.exists():
                print(f"loading {path}")
                ens, peak, n_hours = shedding(pypsa.Network(path), region, noise)
                result = {"ens_MWh": ens, "peak_MW": peak, "shedding_hours": n_hours}
            rows.append({"variant": cell["variant"], "weather_year": cell["year"], "case": case,
                         "duration_hours": hours, "event_start": cell["start"],
                         "event_end": cell["end"], **result})
    if not rows:
        print(f"nothing to plot: no {hours} h event windows yet")
        return
    t = pd.DataFrame(rows)
    t["shed"] = t.peak_MW > noise
    t.to_csv(fig_dir / f"shedding_table_{label}_{hours}h.csv", index=False, float_format="%.1f")
    for variant, g in t.groupby("variant", sort=False):
        cases = list(dict.fromkeys(g.case))
        fig = table_plot(g.set_index(["case", "weather_year"]), cases, years,
                         {y: w for (v, y), w in windows.items() if v == variant}, labels,
                         f"Electricity load shedding in {label} over the whole year, "
                         f"outages of {duration_label(hours)}: {variant}")
        png = fig_dir / f"shedding_table_{label}_{variant}_{hours}h.png"
        fig.savefig(png, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {png}")


if __name__ == "__main__":
    main(*sys.argv[1:])
