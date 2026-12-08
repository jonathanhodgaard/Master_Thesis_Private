# SPDX-License-Identifier: MIT
"""Shared helpers for the duration-campaign plot scripts (not a plot script itself).

  load_config     merge config files in order, as Snakemake's --configfiles
  event_cells     baseline-selected event windows (event_windows.csv) with the
                  network_solved.nc path of every case of that duration
  case_label      'se_de' -> 'SE + DE', 'gas_66pct' -> 'gas -66 %'
  duration_label  2160 -> '90 days'
  worst_window    the 14 days inside an event with the most load shedding
  shedding_price_threshold
                  1.1 x the short-run cost of the most expensive power plant in the model:
                  an electricity price above it can only carry a load-shedding value
"""
from pathlib import Path
import re

import pandas as pd
import yaml

CONFIGS = ["config/config.disruption_common.yaml", "config/config.interconnector_disruption.yaml"]
BASE = "base_weather"
# reference weather year first (black), then Okabe-Ito (colour-blind safe)
YEAR_COLORS = ["#1a1a1a", "#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9"]


def merge(base, extra):
    # nested dict merge, later file wins (as Snakemake does for --configfiles)
    out = dict(base)
    for k, v in (extra or {}).items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(paths):
    cfg = {}
    for path in paths:
        cfg = merge(cfg, yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    return cfg


def ordered_years(cfg):
    """Weather years of the config, the reference (default_weather_year) first."""
    reference = cfg.get("default_weather_year")
    years = list(cfg["weather_years"])
    return [reference] + [y for y in years if y != reference] if reference in years else years


def duration_label(hours):
    if hours == 168:
        return "1 week"
    if hours % 24 == 0:
        return f"{hours // 24} day" + ("s" if hours > 24 else "")
    return f"{hours} hour" + ("s" if hours > 1 else "")


def urban_central_heat(n, region):
    """Return urban-central heat demand (MW) and its hourly aggregate bus price.

    Heat prices are demand-weighted across buses WITHIN each hour. Rural and
    urban-decentral buses are excluded. Zero-demand hours have no aggregate price;
    missing prices on positive-demand buses remain unavailable, never zero.
    """
    import numpy as np

    buses = n.buses.index[(n.buses.location.eq(region) | n.buses.index.to_series().eq(region))
                         & n.buses.carrier.eq("urban central heat")]
    names = n.loads.index[n.loads.bus.isin(buses)]
    demand = n.get_switchable_as_dense("Load", "p_set")[names].mul(-n.loads.loc[names, "sign"])
    by_bus = demand.clip(lower=0).T.groupby(n.loads.loc[names, "bus"]).sum().T.reindex(
        index=n.snapshots, columns=buses, fill_value=0)
    total = by_bus.sum(axis=1)
    prices = n.buses_t.marginal_price.reindex(index=n.snapshots, columns=buses)
    incomplete = (by_bus.gt(0) & ~np.isfinite(prices)).any(axis=1)
    price = (prices.where(by_bus.gt(0), 0) * by_bus).sum(axis=1) / total.where(total.gt(0))
    return total, price.mask(incomplete)


def case_label(stem, labels=None):
    """'se_de' -> 'SE + DE', 'gas_66pct' -> 'gas -66 %'; plotting.case_labels wins."""
    labels = labels or {}
    if stem in labels:
        return labels[stem]
    if stem == BASE:
        return "no outage"
    fuel = re.fullmatch(r"(.+)_(\d+)pct", stem)
    if fuel:
        return f"{fuel[1]} -{fuel[2]} %"
    return " + ".join(part.upper() for part in stem.split("_"))


def event_cells(cfg):
    """One dict per (variant, weather year, duration) whose baseline has event windows:
    variant, year, hours, start, end (end exclusive, model calendar) and paths
    {case stem: network_solved.nc}, baseline first; case stem = case name without the
    duration suffix. All cases of one duration share the window, so they compare 1:1."""
    from scripts.analyse_disruption_windows import select_campaign_windows
    from scripts.disruption_scenarios import scenario_definitions

    campaign = cfg["campaign"]
    if campaign == "baseline":
        raise ValueError("Load a campaign config (interconnector or fuel) after the common one.")
    root = Path(cfg["output_root"])
    cases = scenario_definitions(cfg)
    for variant in cfg["variants"]:
        for year in cfg["weather_years"]:
            base_dir = root / "base_cases" / variant / year
            table = base_dir / "event_windows.csv"
            if not table.exists():
                print(f"no event windows yet: {table}")
                continue
            windows = select_campaign_windows(
                pd.read_csv(table, dtype={"variant": str, "weather_year": str}), campaign)
            for w in windows.sort_values("duration_hours").itertuples():
                hours = int(w.duration_hours)
                paths = {BASE: base_dir / BASE / "network_solved.nc"}
                for case, definition in cases.items():
                    if definition["duration_hours"] == hours:
                        stem = case.removesuffix(f"_{hours}h")
                        paths[stem] = root / campaign / variant / year / case / "network_solved.nc"
                yield {"variant": str(variant), "year": str(year), "hours": hours,
                       "start": pd.Timestamp(w.start), "end": pd.Timestamp(w.end),
                       "paths": paths}


def worst_window(shed, start=None, end=None, fallback=None, days=14):
    """[start, end) of the `days`-day window with the most load shedding (MWh) inside
    [start, end) (default: the whole series). An event shorter than the window gets the
    window centred on it, clipped to the series. Without shedding the window with the
    highest sum of `fallback` (e.g. the electricity price) is used instead, or the middle
    of the event if there is no fallback. Hourly series, end exclusive."""
    index = shed.index
    first, stop = index[0], index[-1] + pd.Timedelta(hours=1)
    start = max(pd.Timestamp(start), first) if start is not None else first
    end = min(pd.Timestamp(end), stop) if end is not None else stop
    span = pd.Timedelta(days=days)
    if end - start <= span:
        begin = start - (span - (end - start)) / 2
    else:
        inside = (index >= start) & (index < end)
        hours = days * 24
        series = shed[inside]
        if series.max() <= 0 and fallback is not None:
            series = fallback.reindex(index)[inside].fillna(0.0)
        if series.max() <= 0:
            begin = start + ((end - start) - span) / 2
        else:   # rolling sum ending at each hour; the first full window wins ties
            total = series.rolling(hours, min_periods=hours).sum()
            begin = total.idxmax() - pd.Timedelta(hours=hours - 1)
    begin = pd.Timestamp(begin).floor("h")
    begin = min(max(begin, first), stop - span) if stop - first >= span else first
    return begin, min(begin + span, stop)


ELECTRIC_CARRIERS = ["AC", "low voltage"]
NOT_PLANTS = r"heat pump|resistive heater|battery|V2G|discharger|DC|distribution|BEV"


def shedding_price_threshold(n, margin=1.1):
    """(threshold EUR/MWh, name of the costliest plant): margin x the highest short-run
    cost of any power plant (fuel -> electricity Link, or Generator on an electricity bus)
    in the whole model. No generator can set a price above it, so a higher electricity
    price can only come from load shedding (directly, imported, or carried by storage).

    Cost per MWh of electricity = (fuel price + operating cost + CO2 cost) / efficiency,
    at each bus's MEDIAN price over the year (robust to scarcity spikes on fuel buses).
    Heat revenue of CHPs is not credited (a higher, safer threshold); the margin covers
    grid losses between regions. Scales with the CO2 and fuel prices of each variant."""
    median = n.buses_t.marginal_price.median()
    carrier = n.buses.carrier
    L = n.links
    elec = carrier.index[carrier.isin(ELECTRIC_CARRIERS)]
    plants = L.index[L.bus1.isin(elec) & ~L.bus0.isin(elec) & (L.p_nom_opt > 1)
                     & (L.efficiency > 0) & ~L.carrier.str.contains(NOT_PLANTS)
                     & ~L.bus0.map(carrier).fillna("").str.contains("heat")]
    costs = {}
    for k in plants:
        c = median.get(L.at[k, "bus0"], 0.0) + L.at[k, "marginal_cost"]
        for col in [c for c in L.columns if re.fullmatch(r"bus[2-9]", c)]:
            b = L.at[k, col]
            if isinstance(b, str) and b and carrier.get(b) == "co2":
                c -= L.at[k, "efficiency" + col[3:]] * median.get(b, 0.0)   # CO2 price < 0
        costs[k] = c / L.at[k, "efficiency"]
    G = n.generators
    gens = G.index[G.bus.isin(elec) & (G.p_nom_opt > 1)
                   & ~G.carrier.str.contains("shedding|load", regex=True)]
    for g in gens:
        costs[g] = float(n.get_switchable_as_dense("Generator", "marginal_cost")[g].median())
    if not costs:
        raise ValueError("No power plants found for the shedding-price threshold.")
    costliest = max(costs, key=costs.get)
    return margin * costs[costliest], costliest
