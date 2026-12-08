# SPDX-License-Identifier: MIT
"""Fuel case x duration consequences: electricity and urban-central district heat.

Case-by-duration tables per configured network variant and weather year, plus
case-by-weather-year tables per variant and duration. Rows are the
no-disruption baseline plus oil/gas/biomass at 33/66/100% restrictions; columns are
configured event durations. Light grey = zero shedding; soft red = shedding;
hatched = not solved. All solved cells show three regular-weight lines:
peak MW, unserved MWh and shedding hours. The mean event price (EUR/MWh) is
written to the CSV only, not drawn.

Shedding metrics cover the WHOLE simulated year, including outside-event effects.
Prices cover [event_start, event_end), including scarcity and negative prices.
Electricity: duration-weighted mean at plotting.region (AC by default), or
plotting.fuel_shedding_table.price_bus. Heat: urban-central buses ONLY, demand-weighted
across buses each hour, then duration-weighted over event hours with heat demand.
Rural and urban-decentral heat are excluded. Baseline prices use each duration's
window; whole-year baseline shedding is repeated across columns.

No title, event-date header or explanatory footer. Durations, case labels and a
short colour legend remain. All variants/weather years are included by default;
plotting.fuel_shedding_table.weather_years may select specific weather years.
Figures without any solved fuel case are skipped.

  python scripts/plot_fuel_shedding_table.py config/config.disruption_common.yaml config/config.fuel_disruption.yaml

Output: {output_root}/fuel/plots/shedding_table/
  fuel_shedding_table_<label>_<kind>_<variant>_<year>.png / .svg
  fuel_shedding_weather_table_<label>_<kind>_<variant>_<hours>h.png / .svg
  fuel_shedding_table_<label>.csv (both kinds, four metrics and event dates)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import pandas as pd
import pypsa

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.disruption_plot_helpers import BASE, event_cells, load_config, ordered_years  # noqa: E402
from scripts.plot_shedding_duration_table import (  # noqa: E402
    event_mean_price, network_results, save, table_plot as duration_table,
)
from scripts.plot_fuel_duration_spread import KINDS, shedding as sector_shedding  # noqa: E402

CONFIGS = ["config/config.disruption_common.yaml", "config/config.fuel_disruption.yaml"]


def shedding(n, region, noise):
    """Legacy two-metric API; the table uses network_results for its metrics."""
    return {kind: values[:2] for kind, values in sector_shedding(n, region, noise).items()}


def table_plot(t, cases, durations, labels):
    """Same layout as interconnector tables, with separators between fuel groups."""
    fig = duration_table(t, cases, durations, labels)
    ax = fig.axes[0]
    for i in range(1, len(cases)):
        if cases[i - 1] != BASE and cases[i].split("_")[0] != cases[i - 1].split("_")[0]:
            ax.axhline(len(cases) - i, color="#8d979f", lw=.8)
    return fig


def main(*config_paths):
    from scripts.plot_shedding_table import table_plot as weather_table

    cfg = load_config(config_paths or CONFIGS)["disruption"]
    if cfg["campaign"] != "fuel":
        raise ValueError("Load config.fuel_disruption.yaml after the common config.")
    opts = cfg.get("plotting", {})
    table_opts = opts.get("fuel_shedding_table") or {}
    region, label = opts.get("region", "DK0 0AC"), opts.get("region_label", "DK2")
    price_bus = table_opts.get("price_bus", region)
    noise = float(opts.get("shed_noise_mw", .1))
    labels = {BASE: "no fuel cut", **(opts.get("case_labels") or {})}
    if table_opts.get("weather_years"):
        cfg = {**cfg, "weather_years": {y: cfg["weather_years"][y] for y in table_opts["weather_years"]}}
    directory = Path(cfg["output_root"]) / "fuel" / "plots" / "shedding_table"
    directory.mkdir(parents=True, exist_ok=True)
    rows, base_cache = [], {}
    for cell in event_cells(cfg):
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
            for kind in KINDS:
                result = dict(ens_MWh=float("nan"), peak_MW=float("nan"),
                              shedding_hours=pd.NA, mean_price_EUR_per_MWh=float("nan"))
                if kind in profiles:
                    metrics, prices = profiles[kind]
                    mean = event_mean_price(prices, weights, cell["start"], cell["end"])
                    result = {**metrics, "mean_price_EUR_per_MWh": mean}
                    if pd.isna(mean):
                        print(f"  event price unavailable for {kind}; displaying n/a")
                rows.append(dict(variant=cell["variant"], weather_year=cell["year"],
                                 kind=kind, case=case, duration_hours=cell["hours"],
                                 event_start=cell["start"], event_end=cell["end"],
                                 price_bus=price_bus if kind == "electricity" else "urban central heat (demand-weighted)",
                                 **result))
    if not rows:
        print("nothing to plot: no event windows yet")
        return
    table = pd.DataFrame(rows)
    table["shed"] = table.peak_MW > noise
    table.to_csv(directory / f"fuel_shedding_table_{label}.csv", index=False, float_format="%.1f")
    for (variant, year), group in table.groupby(["variant", "weather_year"], sort=False):
        if not group[group.case.ne(BASE)].ens_MWh.notna().any():
            print(f"skipping {variant} {year}: no fuel case solved")
            continue
        cases = list(dict.fromkeys(group.case))
        durations = sorted(group.duration_hours.unique())
        for kind in KINDS:
            data = group[group.kind.eq(kind)].set_index(["case", "duration_hours"])
            fig = table_plot(data, cases, durations, labels)
            save(fig, directory / f"fuel_shedding_table_{label}_{kind}_{variant}_{year}.png")

    years = ordered_years(cfg)
    for (variant, kind, hours), group in table.groupby(["variant", "kind", "duration_hours"], sort=False):
        if not group[group.case.ne(BASE)].ens_MWh.notna().any():
            continue
        cases = list(dict.fromkeys(group.case))
        fig = weather_table(group.set_index(["case", "weather_year"]), cases, years, labels=labels)
        for i in range(1, len(cases)):
            if cases[i - 1] != BASE and cases[i].split("_")[0] != cases[i - 1].split("_")[0]:
                fig.axes[0].axhline(len(cases) - i, color="#8d979f", lw=.8)
        save(fig, directory / f"fuel_shedding_weather_table_{label}_{kind}_{variant}_{hours}h.png")


if __name__ == "__main__":
    main(*sys.argv[1:])
