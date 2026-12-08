# SPDX-License-Identifier: MIT
"""Interconnector cases x weather years: electricity and urban-central heat.

All configured outage durations are included; plotting.shedding_table.duration_hours
can select a single duration or a list. All configured networks and weather years
are included. Light grey = zero shedding; soft red = shedding; hatched = unsolved.
Each solved cell shows peak MW, annual ENS (MWh) and annual shedding hours. The
CSV also holds the mean price during that weather year's event window (including
scarcity prices); it is not drawn in the cells.

Heat uses ONLY urban-central buses, with hourly demand-weighted bus prices then
an event-duration-weighted mean over hours with heat demand. Electricity uses the
AC bus at plotting.region or plotting.shedding_table.price_bus. Baseline outcomes
are shown explicitly: a shortfall can exist even without an interconnector outage.
No overall title or event-date text. Weather-year/case labels and the short colour
legend remain, matching the case-by-duration tables.

  python scripts/plot_shedding_table.py config/config.disruption_common.yaml config/config.interconnector_disruption.yaml

Outputs under {output_root}/interconnector/plots/shedding_table/:
  shedding_table_<label>_<variant>_<hours>h.png / .svg (electricity, existing names)
  shedding_table_<label>_district_heat_<variant>_<hours>h.png / .svg
  shedding_table_<label>_<hours>h.csv (electricity)
  shedding_table_<label>_district_heat_<hours>h.csv
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import pandas as pd
import pypsa

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.disruption_plot_helpers import (  # noqa: E402
    BASE, CONFIGS, event_cells, load_config, ordered_years,
)
from scripts.outage_helpers import missing_demand, region_balance  # noqa: E402

DEFAULT_HOURS = 2160


def shedding(n, region, noise):
    """Annual electricity ENS, peak MW and hours. Shared by the spread plot scripts."""
    shed = missing_demand(region_balance(n, region, "power", noise)).shed_MW
    weights = n.snapshot_weightings.generators.reindex(shed.index).fillna(1.0)
    return float((shed * weights).sum()), float(shed.max()), int((shed > noise).sum())


def table_plot(t, cases, years, windows=None, labels=None, title=None):
    """Use the common three-metric cell layout, with weather years as the columns.

    windows/title remain accepted for older callers, but are intentionally omitted
    from the figure. Imports are lazy because duration/spread scripts use shedding().
    """
    from scripts.plot_shedding_duration_table import table_plot as duration_table

    positions = {year: j + 1 for j, year in enumerate(years)}
    rows = t.reset_index()
    rows["duration_hours"] = rows.weather_year.map(positions)
    fig = duration_table(rows.set_index(["case", "duration_hours"]), cases,
                         list(positions.values()), labels or {})
    fig.axes[0].set_xticklabels([year + (" (reference)" if j == 0 else "")
                                for j, year in enumerate(years)], fontsize=9)
    return fig


def main(*config_paths):
    # Avoid an import cycle: plot_shedding_duration_table imports shedding above.
    from scripts.plot_shedding_duration_table import event_mean_price, network_results, save

    cfg = load_config(config_paths or CONFIGS)["disruption"]
    if cfg["campaign"] != "interconnector":
        raise ValueError("Load config.interconnector_disruption.yaml after the common config.")
    opts = cfg.get("plotting", {})
    table_opts = opts.get("shedding_table") or {}
    region, label = opts.get("region", "DK0 0AC"), opts.get("region_label", "DK2")
    noise = float(opts.get("shed_noise_mw", .1))
    labels = opts.get("case_labels") or {}
    price_bus = table_opts.get("price_bus", region)
    selected = table_opts.get("duration_hours", cfg.get("durations_hours", [DEFAULT_HOURS]))
    durations = {int(h) for h in (selected if isinstance(selected, (list, tuple)) else [selected])}
    years = ordered_years(cfg)
    directory = Path(cfg["output_root"]) / "interconnector" / "plots" / "shedding_table"
    directory.mkdir(parents=True, exist_ok=True)
    rows, base_cache = [], {}
    for cell in event_cells(cfg):
        hours = cell["hours"]
        if hours not in durations:
            continue
        for case, path in cell["paths"].items():
            profiles, weights = {}, None
            if case == BASE and path in base_cache:
                profiles, weights = base_cache[path]
            elif path.exists():
                print(f"loading {path}")
                n = pypsa.Network(path)
                profiles = network_results(n, region, noise, price_bus)
                weights = n.snapshot_weightings.generators.copy()
                if case == BASE:
                    base_cache[path] = (profiles, weights)
                del n
            for kind in ("electricity", "district_heat"):
                result = dict(ens_MWh=float("nan"), peak_MW=float("nan"),
                              shedding_hours=pd.NA, mean_price_EUR_per_MWh=float("nan"))
                if kind in profiles:
                    metrics, prices = profiles[kind]
                    mean = event_mean_price(prices, weights, cell["start"], cell["end"])
                    result = {**metrics, "mean_price_EUR_per_MWh": mean}
                rows.append(dict(variant=cell["variant"], weather_year=cell["year"], case=case,
                                 kind=kind, duration_hours=hours, event_start=cell["start"],
                                 event_end=cell["end"], price_bus=price_bus if kind == "electricity"
                                 else "urban central heat (demand-weighted)", **result))
    if not rows:
        print("nothing to plot: no selected event windows yet")
        return
    table = pd.DataFrame(rows)
    table["shed"] = table.peak_MW > noise
    for (kind, hours), group in table.groupby(["kind", "duration_hours"], sort=False):
        name = label if kind == "electricity" else f"{label}_district_heat"
        group.to_csv(directory / f"shedding_table_{name}_{hours}h.csv", index=False, float_format="%.1f")
        for variant, data in group.groupby("variant", sort=False):
            cases = list(dict.fromkeys(data.case))
            fig = table_plot(data.set_index(["case", "weather_year"]), cases, years, labels=labels)
            save(fig, directory / f"shedding_table_{name}_{variant}_{hours}h.png")


if __name__ == "__main__":
    main(*sys.argv[1:])
