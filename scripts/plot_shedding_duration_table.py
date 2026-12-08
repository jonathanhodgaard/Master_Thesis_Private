# SPDX-License-Identifier: MIT
"""Electricity AND urban-central heat shortfalls/prices: case x duration tables.

Standalone (not part of the Snakemake workflow), interconnector campaign. One table per kind,
network variant and weather year (plotting.shedding_table.weather_years, default:
disruption.default_weather_year only):
  rows    = no-outage baseline (reference) + the interconnector cases (SE, DE, DK1, pairs, all)
  columns = event durations (1 hour, 1 day, 1 week, 30 days, 90 days)
  cell    = red if the selected kind's shedding exceeds plotting.shed_noise_mw (default
            0.1 MW) in ANY hour of the whole simulated year, also outside the event
            (e.g. while storage refills afterwards); light grey otherwise.
            Unsolved cells are hatched and labelled, distinct from zero shedding.
            Every solved cell reports peak shedding (MW), energy not served (MWh),
            hours with shedding (all over the whole simulated year), and the mean
            electricity price over [event_start, event_end), including scarcity hours.
            Prices are weighted by snapshot duration, not demand. The price bus is
            plotting.shedding_table.price_bus (default: plotting.region, DK2's AC bus).
            Heat tables use ONLY urban central heat buses. Mean heat price is the
            duration-weighted event mean of hourly demand-weighted bus prices,
            including scarcity/negative prices. Zero-demand heat hours are excluded.
A second figure per variant and weather year has only the focus case
(plotting.shedding_table.focus_case, default se_de_dk1 = all three cables out), one cell
per duration, with the same four metrics. Both figures omit titles and explanatory
footers, keeping only row/column labels and a short colour legend.
The baseline row is the same no-outage run in every column: if it is red, shedding in a
case is not (only) caused by the outage.

Reads {output_root}/base_cases/{variant}/{weather_year}/event_windows.csv and the
network_solved.nc files that exist. Run from the repository root, config files merged in
order (common file first)::

    pixi run python scripts/plot_shedding_duration_table.py config/config.disruption_common.yaml config/config.interconnector_disruption.yaml

Output: {output_root}/interconnector/plots/shedding_table/
    shedding_duration_table_<label>_<variant>_<weather year>.png / .svg
    shedding_duration_focus_<label>_<variant>_<weather year>_<focus case>.png / .svg
    shedding_duration_table_<label>.csv     one row per variant, weather year, case and duration
    Heat equivalents insert _district_heat immediately after <label>, for both full
    tables and focus figures, with a separate CSV. Electricity names stay unchanged.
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
from scripts.disruption_plot_helpers import (  # noqa: E402
    BASE, CONFIGS, case_label, duration_label, event_cells, load_config, urban_central_heat,
)
from scripts.plot_shedding_table import shedding  # noqa: E402
from scripts.plot_fuel_duration_spread import shedding as sector_shedding  # noqa: E402

ZERO, RED, MISSING = "#f0f1f2", "#f3d0ce", "#fafafa"


def event_mean_price(prices, weights, start, end):
    """Duration-weighted event mean; incomplete prices are unavailable, never zero.

    The no-outage run uses a different window for each duration, just like its cases.
    Scarcity and negative prices are retained without clipping or replacement.
    """
    prices = prices.loc[(prices.index >= start) & (prices.index < end)]
    weights = weights.reindex(prices.index)
    if (prices.empty or not np.isfinite(prices).all() or not np.isfinite(weights).all()
            or (weights < 0).any() or weights.sum() <= 0):
        return float("nan")
    return float((prices * weights).sum() / weights.sum())


def network_results(n, region, noise, price_bus):
    """Whole-year shedding and hourly prices for electricity and urban-central heat."""
    electric = shedding(n, region, noise)
    heat = sector_shedding(n, region, noise)["district_heat"]
    electric_price = n.buses_t.marginal_price.get(
        price_bus, pd.Series(index=n.snapshots, dtype=float)).reindex(n.snapshots).copy()
    demand, heat_price = urban_central_heat(n, region)
    result = {}
    for kind, values, prices in [("electricity", electric, electric_price),
                                 ("district_heat", heat, heat_price[demand.gt(0)].copy())]:
        ens, peak, hours = values
        result[kind] = ({"ens_MWh": ens, "peak_MW": peak, "shedding_hours": hours}, prices)
    return result


def table_plot(t, cases, durations, labels):
    """Four metrics per cell, with colour indicating whole-year shedding only."""
    fig, ax = plt.subplots(figsize=(2.15 * len(durations) + 2.2, 0.82 * len(cases) + 0.7),
                           constrained_layout=True)
    for i, case in enumerate(cases):
        y = len(cases) - 1 - i
        for j, hours in enumerate(durations):
            row = t.loc[(case, hours)] if (case, hours) in t.index else None
            if row is None or pd.isna(row.ens_MWh):
                color, text, hatch = MISSING, "not solved", "///"
            else:
                color, hatch = (RED if row.shed else ZERO), None
                price = row.mean_price_EUR_per_MWh
                price_text = f"{price:,.0f} €/MWh" if pd.notna(price) else "n/a"
                text = (f"Peak: {row.peak_MW:,.0f} MW\n"
                        f"ENS: {row.ens_MWh:,.0f} MWh\n"
                        f"Hours: {int(row.shedding_hours):,} h\n"
                        f"Mean price: {price_text}")
            ax.add_patch(plt.Rectangle((j, y), 1, 1, facecolor=color,
                                      edgecolor="#b8bdc2" if hatch else "white",
                                      lw=0.5 if hatch else 2, hatch=hatch))
            ax.text(j + 0.5, y + 0.5, text, ha="center", va="center", fontsize=8,
                    linespacing=1.35, fontweight="normal", color="#243440")
    if cases and cases[0] == BASE:   # line between the reference row and the outage cases
        ax.axhline(len(cases) - 1, color="#8d979f", lw=0.8)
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
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=c) for c in (ZERO, RED)]
    legend_labels = ["Zero shedding", "Shedding occurs"]
    if any(p.get_hatch() for p in ax.patches):
        handles.append(plt.Rectangle((0, 0), 1, 1, facecolor=MISSING,
                                     edgecolor="#b8bdc2", hatch="///"))
        legend_labels.append("Not solved")
    fig.legend(handles, legend_labels,
               loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    return fig


def focus_plot(t, case, durations, labels):
    """Same layout and metrics for the selected case only."""
    return table_plot(t, [case], durations, labels)


def save(fig, path):
    for suffix in (".png", ".svg"):
        output = path.with_suffix(suffix)
        fig.savefig(output, dpi=200, bbox_inches="tight")
        print(f"wrote {output}")
    plt.close(fig)


def main(*config_paths):
    cfg = load_config(config_paths or CONFIGS)["disruption"]
    if cfg["campaign"] != "interconnector":
        raise ValueError("Load config.interconnector_disruption.yaml after the common config.")
    opts = cfg.get("plotting", {})
    region, label = opts.get("region", "DK0 0AC"), opts.get("region_label", "DK2")
    noise = float(opts.get("shed_noise_mw", 0.1))
    labels = opts.get("case_labels") or {}
    table_opts = opts.get("shedding_table") or {}
    price_bus = table_opts.get("price_bus", region)
    years = table_opts.get("weather_years") or [cfg["default_weather_year"]]
    focus = table_opts.get("focus_case", "se_de_dk1")
    cfg["weather_years"] = {y: cfg["weather_years"][y] for y in years}
    fig_dir = Path(cfg["output_root"]) / cfg["campaign"] / "plots" / "shedding_table"
    fig_dir.mkdir(parents=True, exist_ok=True)

    rows, base_cache = [], {}
    for cell in event_cells(cfg):
        for case, path in cell["paths"].items():
            key = (cell["variant"], cell["year"], case, cell["hours"])
            profiles, weights = {}, None
            if case == BASE and (cell["variant"], cell["year"]) in base_cache:
                profiles, weights = base_cache[(cell["variant"], cell["year"])]
            elif path.exists():
                print(f"loading {path}")
                n = pypsa.Network(path)
                profiles = network_results(n, region, noise, price_bus)
                weights = n.snapshot_weightings.generators.copy()
                if case == BASE:
                    base_cache[(cell["variant"], cell["year"])] = (profiles, weights)
                del n
            for kind in ("electricity", "district_heat"):
                result = {"ens_MWh": float("nan"), "peak_MW": float("nan"),
                          "shedding_hours": pd.NA, "mean_price_EUR_per_MWh": float("nan")}
                if kind in profiles:
                    metrics, prices = profiles[kind]
                    mean = event_mean_price(prices, weights, cell["start"], cell["end"])
                    result = {**metrics, "mean_price_EUR_per_MWh": mean}
                    if pd.isna(mean):
                        print(f"  event price unavailable for {kind}; displaying n/a")
                rows.append(dict(zip(("variant", "weather_year", "case", "duration_hours"), key),
                                 kind=kind, event_start=cell["start"], event_end=cell["end"],
                                 price_bus=price_bus if kind == "electricity" else "urban central heat (demand-weighted)",
                                 **result))
    if not rows:
        print("nothing to plot")
        return
    t = pd.DataFrame(rows)
    t["shed"] = t.peak_MW > noise
    for kind, g in t.groupby("kind", sort=False):
        suffix = label if kind == "electricity" else f"{label}_district_heat"
        g.to_csv(fig_dir / f"shedding_duration_table_{suffix}.csv", index=False, float_format="%.1f")
    for (kind, variant, year), g in t.groupby(["kind", "variant", "weather_year"], sort=False):
        suffix = label if kind == "electricity" else f"{label}_district_heat"
        cases = list(dict.fromkeys(g.case))
        durations = sorted(g.duration_hours.unique())
        fig = table_plot(g.set_index(["case", "duration_hours"]), cases, durations, labels)
        png = fig_dir / f"shedding_duration_table_{suffix}_{variant}_{year}.png"
        save(fig, png)
        if focus not in cases:
            print(f"focus case {focus} not in {variant} {year}: no focus figure")
            continue
        fig = focus_plot(g.set_index(["case", "duration_hours"]), focus, durations, labels)
        png = fig_dir / f"shedding_duration_focus_{suffix}_{variant}_{year}_{focus}.png"
        save(fig, png)


if __name__ == "__main__":
    main(*sys.argv[1:])
