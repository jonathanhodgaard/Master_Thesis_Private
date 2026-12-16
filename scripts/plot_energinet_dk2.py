# SPDX-License-Identifier: MIT
"""How DK2 met its electricity demand in a real year, from Energinet's settlement data.

Same definition and style as the modelled "demand_shares" figure in
plot_outage_dispatch.py: demand = DK2's own generation + net imports.

Data: Energi Data Service (https://www.energidataservice.dk), hourly, price area DK2:
  - ProductionConsumptionSettlement: wind, solar, thermal, exchange, gross consumption
  - DeclarationProduction: thermal generation per fuel
The first run downloads both and stores them as CSV in data/energinet/. Later runs read
those files, so the figure does not change if Energinet revises its numbers. Use
--refresh to download again.

    python scripts/plot_energinet_dk2.py              # 2025
    python scripts/plot_energinet_dk2.py --year 2024

Writes to results/energinet/: the figure (PNG) and the numbers behind it (CSV).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.plot_outage_dispatch import _finish_bar, _pct, _share_bar, save  # noqa: E402

API = "https://api.energidataservice.dk/dataset/"
AREA = "DK2"
DATA_DIR = ROOT / "data/energinet"
OUT_DIR = ROOT / "results/energinet"

# Settlement columns (MWh per hour) behind each group
WIND_SOLAR = {
    "Offshore wind": ["OffshoreWindLt100MW_MWh", "OffshoreWindGe100MW_MWh"],
    "Onshore wind": ["OnshoreWindLt50kW_MWh", "OnshoreWindGe50kW_MWh"],
    "Solar": ["SolarPowerLt10kW_MWh", "SolarPowerGe10Lt40kW_MWh",
              "SolarPowerGe40kW_MWh", "SolarPowerSelfConMWh"],
}
THERMAL_GRID = ["CentralPowerMWh", "LocalPowerMWh", "CommercialPowerMWh"]
# no fuel is given for these: own use at thermal plants, hydro (0 in DK2), unknown
NO_FUEL = ["LocalPowerSelfConMWh", "HydroPowerMWh", "UnknownProdMWh"]
# positive = import. Germany = Kontek + Kriegers Flak
EXCHANGE = {"Sweden": "ExchangeSE_MWh", "Germany": "ExchangeGE_MWh",
            "DK1": "ExchangeGreatBelt_MWh"}
DEMAND = "GrossConsumptionMWh"

# Fuels of the declaration data -> group
FUELS = {
    "Wood": "Biomass", "Straw": "Biomass", "Waste": "Waste", "FossilGas": "Natural gas",
    "BioGas": "Other", "Fossil Oil": "Other", "Coal": "Other",
}
# The thesis colours of the matching model groups (PyPSA-Eur tech_colors)
COLORS = {
    "Offshore wind": "#6895dd", "Onshore wind": "#235ebc", "Solar": "#f9d002",
    "Biomass": "#9d9042", "Natural gas": "#8d5e56", "Waste": "#e3d37d", "Other": "#d9d9d9",
}


# ---- data ----------------------------------------------------------------------------
def download(dataset, year, filters, columns):
    params = {"start": f"{year}-01-01", "end": f"{year + 1}-01-01", "limit": 0,
              "filter": json.dumps(filters), "columns": ",".join(columns)}
    for _ in range(3):
        r = requests.get(API + dataset, params=params, timeout=300)
        if r.status_code != 429:
            break
        print(f"{dataset}: rate limit reached, trying again in 5 minutes")
        time.sleep(305)
    r.raise_for_status()
    return pd.DataFrame(r.json()["records"])


def load(dataset, year, filters, columns, refresh):
    path = DATA_DIR / f"{dataset}_{AREA}_{year}.csv"
    if refresh or not path.exists():
        print(f"downloading {dataset} {year}")
        data = download(dataset, year, filters, columns)
        path.parent.mkdir(parents=True, exist_ok=True)
        data.to_csv(path, index=False)
    return pd.read_csv(path)


def load_settlement(year, refresh=False):
    columns = sum(WIND_SOLAR.values(), []) + THERMAL_GRID + NO_FUEL + [*EXCHANGE.values(), DEMAND]
    data = load("ProductionConsumptionSettlement", year, {"PriceArea": AREA},
                ["HourUTC", *columns], refresh)
    hours = 8784 if pd.Timestamp(year, 1, 1).is_leap_year else 8760
    if len(data) != hours or data.HourUTC.duplicated().any():
        raise ValueError(f"expected {hours} unique hours in {year}, got {len(data)} rows")
    return data.set_index("HourUTC").fillna(0.0)


def load_fuels(year, refresh=False):
    # The allocation method only changes how emissions are split between power and heat,
    # but every method repeats the same production, so exactly one must be selected.
    data = load("DeclarationProduction", year, {"PriceArea": AREA, "FuelAllocationMethod": "125%"},
                ["HourUTC", "Version", "ProductionType", "DeliveryType", "Production_MWh"], refresh)
    # An hour can exist in two versions: keep the final one
    data = data.sort_values("Version", key=lambda s: s.ne("Final")).drop_duplicates(
        ["HourUTC", "ProductionType", "DeliveryType"])
    return data[data.DeliveryType.eq("Grid") & data.ProductionType.isin(FUELS)]


# ---- balance -------------------------------------------------------------------------
def annual_balance(settlement, fuels, tolerance=0.01):
    # Annual supply per group, net flow per neighbour and demand, all in TWh.
    total = settlement.sum() / 1e6
    supply = pd.Series({g: total[c].sum() for g, c in WIND_SOLAR.items()})
    by_fuel = fuels.groupby("ProductionType").Production_MWh.sum() / 1e6

    # The two datasets must agree on the thermal generation
    thermal = total[THERMAL_GRID].sum()
    if abs(by_fuel.sum() - thermal) > tolerance * thermal:
        raise ValueError(f"fuels sum to {by_fuel.sum():.3f} TWh, thermal plants to {thermal:.3f} TWh")
    supply = pd.concat([supply, by_fuel.groupby(FUELS).sum()])
    supply["Other"] = (supply.get("Other", 0.0) + total[NO_FUEL].sum()
                       + thermal - by_fuel.sum())     # rounding between the datasets

    exchange = pd.Series({name: total[c] for name, c in EXCHANGE.items()})
    demand = total[DEMAND]
    gap = supply.sum() + exchange.sum() - demand
    if abs(gap) > 0.001 * demand:
        raise ValueError(f"supply and demand differ by {gap:+.3f} TWh")
    return supply, exchange, demand, by_fuel


def plot(supply, exchange, demand):
    shares = supply / demand * 100
    if exchange.sum() <= 0:
        raise ValueError("DK2 is a net exporter: shares would exceed 100 %")
    shares["Net imports"] = exchange.sum() / demand * 100
    other = shares.pop("Other")
    shares = shares.sort_values(ascending=False)
    shares["Other"] = other     # always last
    flows = ", ".join(f"{name} {twh:+.1f}" for name, twh in exchange.items())
    labels = {"Net imports": f"Net imports  {_pct(shares['Net imports'])}  ({flows} TWh)"}
    fig, ax, right = _share_bar(shares, COLORS, labels)
    _finish_bar(ax, right, len(shares))
    return fig, shares


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--year", type=int, default=2025)
    parser.add_argument("--refresh", action="store_true", help="download the data again")
    args = parser.parse_args()

    supply, exchange, demand, by_fuel = annual_balance(
        load_settlement(args.year, args.refresh), load_fuels(args.year, args.refresh))
    fig, shares = plot(supply, exchange, demand)

    name = f"demand_shares_{AREA}_energinet_{args.year}"
    save(fig, OUT_DIR / f"{name}.png")
    table = pd.concat({
        "share": pd.DataFrame({"TWh": shares * demand / 100, "percent_of_demand": shares}),
        "net import from": pd.DataFrame({"TWh": exchange, "percent_of_demand": exchange / demand * 100}),
        "fuel": pd.DataFrame({"TWh": by_fuel, "percent_of_demand": by_fuel / demand * 100}),
    }, names=["kind", "name"])
    table.to_csv(OUT_DIR / f"{name}.csv")
    print(f"{AREA} {args.year}: demand {demand:.2f} TWh\n{table.round(2).to_string()}")


if __name__ == "__main__":
    main()
