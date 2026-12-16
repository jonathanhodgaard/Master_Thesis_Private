# SPDX-License-Identifier: MIT
"""Recalculate every number written in the thesis section "Presentation of the 3 networks".

Run on your own computer from the repository root (about a minute, only reads the networks)::

    python scripts/thesis_numbers.py

Each ``c.add(...)`` line is one number in the Overleaf text: where it is used, the
number exactly as written, and how it is calculated. If a number in the text is
changed, change the written number here too. Output in results/thesis_numbers/:

    thesis_numbers.csv    written vs calculated, with a match column
    capacities.csv        all installed capacities (MW, MWh) per network
    annual_balance.csv    annual supply and use (TWh) per technology and network

A number matches if the calculated value, rounded to as many decimals as written,
is the same. Numbers written as "about" get a tolerance instead.

Same functions as the thesis figures: collect_capacities, region_balance,
demand_shares and production_shares. DK2 (Zealand) is bus "DK0 0AC" in the model.
"""

import argparse
import logging
from pathlib import Path
import sys

import pandas as pd
import pypsa

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import outage_helpers as helpers  # noqa: E402
from scripts.plot_base_capacities import collect_capacities  # noqa: E402
from scripts.plot_outage_dispatch import demand_shares, production_shares  # noqa: E402

REGION = "DK0 0AC"
NETWORKS = {
    "2025": "results/solved_networks/base_weather/network_solved.nc",
    "2035 without V2G": "results/solved_networks/base2035wov2g/network_solved.nc",
    "2035 with V2G": "results/solved_networks/base2035wV2G/network_solved.nc",
}
EL, DH, DEC, RUR = "Electricity", "Urban central heat", "Urban decentral heat", "Rural heat"
SE, DE, DK1 = "Øresund (SE)", "Kontek (DE)", "Great Belt (DK1)"
WIND, VRE = ["Onshore wind", "Offshore wind"], ["Onshore wind", "Offshore wind", "Solar"]
CHP, P2H = ["Biomass CHP", "Waste CHP", "Gas CHP"], ["Heat pumps", "Resistive heaters"]
WINTER, SUMMER = (12, 1, 2), (6, 7, 8)
SHED_NOISE_MW = 1.0   # hourly shedding below this is solver noise


class Network:
    """One solved network with the few calculations the text needs."""

    def __init__(self, path):
        self.n = n = pypsa.Network(path)
        self.power = helpers.region_balance(n, REGION, "power", SHED_NOISE_MW)
        self.heat = helpers.region_balance(n, REGION, "heat", SHED_NOISE_MW)
        table, unpaired = collect_capacities(n, REGION)
        self.table = table
        self.capacity = table.set_index(["panel", "carrier"])
        self.unpaired = unpaired
        self.price = n.buses_t.marginal_price[REGION]
        self.cables = helpers.interconnector_groups(self.power)
        self.net_import = self.power[self.cables].sum(axis=1)
        self.wind = self.power[WIND].sum(axis=1)

    # capacities (MW, MWh)
    def mw(self, panel, *carriers):
        return sum(self.capacity.power_MW.get((panel, c), 0.0) for c in carriers)

    def mwh(self, panel, carrier):
        return self.capacity.energy_MWh.get((panel, carrier), 0.0)

    def total(self, panel):
        """Generation capacity without storage discharge."""
        t = self.table
        return t.power_MW[(t.panel == panel) & ~t.storage.astype(bool)].sum()

    def vre_mw(self):
        return self.mw(EL, "onwind", "offwind-ac", "solar", "solar rooftop")

    # annual energy (TWh)
    @staticmethod
    def _twh(balance, groups, sign):
        groups = [groups] if isinstance(groups, str) else groups
        return sum((sign * balance[g]).clip(lower=0).sum() for g in groups if g in balance) / 1e6

    def supply(self, groups, kind="power"):
        return self._twh(getattr(self, kind), groups, 1)

    def use(self, groups, kind="power"):
        return self._twh(getattr(self, kind), groups, -1)

    def net(self, cables):
        """Net import (TWh), negative = net export."""
        cables = [cables] if isinstance(cables, str) else cables
        return self.power[cables].sum().sum() / 1e6

    # shares (%)
    def demand_share(self, groups, kind="power"):
        return self._share(demand_shares(getattr(self, kind))[0], groups)

    def production_share(self, groups):
        return self._share(production_shares(self.power)[0], groups)

    @staticmethod
    def _share(shares, groups):
        groups = [groups] if isinstance(groups, str) else groups
        return sum(shares.get(g, 0.0) for g in groups)

    @staticmethod
    def hours(condition):
        """Share of all hours (%)."""
        return 100 * condition.mean()

    def mean_gw(self, series, months):
        return series[series.index.month.isin(months)].mean() / 1e3

    # single components
    def link_twh(self, name, port=0):
        flows = self.n.links_t[f"p{port}"]
        return flows[name].sum() / 1e6 if name in flows else 0.0

    def curtailed(self, carrier):
        """(available, unused) generation in TWh."""
        name = f"{REGION} 0 {carrier}"
        available = (self.n.generators_t.p_max_pu[name] * self.n.generators.p_nom[name]).sum()
        return available / 1e6, (available - self.n.generators_t.p[name].sum()) / 1e6

    def waste_without_energy(self):
        """Share of the waste (%) disposed of without producing power or heat."""
        arriving = self.n.generators_t.p[f"{REGION} non-sequestered HVC material arrivals"].sum() / 1e6
        return 100 * self.link_twh(f"{REGION} HVC to air") / arriving

    def load_mw(self, name):
        return self.n.get_switchable_as_dense("Load", "p_set")[name].max()

    def electrolysis_use(self):
        """Hourly use of the electrolysis capacity (%)."""
        name = f"{REGION} H2 Electrolysis"
        return 100 * self.n.links_t.p0[name] / self.n.links.p_nom[name]

    def co2_price(self):
        return -self.n.buses_t.marginal_price["co2 atmosphere"].mean()

    def shedding(self):
        """Power and heat load shedding in DK2 (MWh)."""
        return sum(b["Load shedding"].sum() for b in (self.power, self.heat) if "Load shedding" in b)


class Checks:
    def __init__(self):
        self.rows = []

    def add(self, section, what, written, value, unit, tolerance=None):
        """written: the number as in the text, e.g. "6,564" or "30.8"."""
        number = float(written.replace(",", ""))
        decimals = len(written.split(".")[1]) if "." in written else 0
        value = float(value)
        match = (abs(value - number) <= tolerance if tolerance is not None
                 else abs(round(value, decimals) - number) < 1e-9)
        self.rows.append({"section": section, "number": what, "written": written,
                          "calculated": round(value, decimals + 2), "unit": unit,
                          "rule": f"+/- {tolerance:g}" if tolerance is not None else "rounded",
                          "match": "yes" if match else "NO"})


def numbers_2025(c, a):
    s = "2025 capacities"
    thermal = a.total(EL) - a.vre_mw()
    c.add(s, "Wind and solar capacity", "3,436", a.vre_mw(), "MW")
    c.add(s, "Wind and solar, share of capacity", "61.6", 100 * a.vre_mw() / a.total(EL), "%")
    c.add(s, "Thermal capacity", "2,143", thermal, "MW")
    c.add(s, "Thermal, share of capacity", "38.4", 100 * thermal / a.total(EL), "%")
    c.add(s, "Biomass CHP, share of capacity", "21",
          100 * a.mw(EL, "urban central solid biomass CHP") / a.total(EL), "%")
    c.add(s, "Urban central heat, total", "7,277", a.total(DH), "MW")
    c.add(s, "Water tanks, discharge", "690", a.mw(DH, "urban central water tanks discharger"), "MW")
    c.add(s, "Water tanks, storage", "41.6", a.mwh(DH, "urban central water tanks discharger") / 1e3, "GWh")
    c.add(s, "Water pits, discharge", "300", a.mw(DH, "urban central water pits discharger"), "MW")
    c.add(s, "Water pits, storage", "45", a.mwh(DH, "urban central water pits discharger") / 1e3, "GWh")
    for panel, key, total, shares, tank_mw, tank_mwh in [
        (DEC, "urban decentral", "3,113",
         {"biomass boiler": "35.5", "air heat pump": "31.5", "gas boiler": "27.0"}, "1,898", "285"),
        (RUR, "rural", "1,136",
         {"gas boiler": "39.2", "biomass boiler": "29.6", "air heat pump": "26.3"}, "477", "72"),
    ]:
        c.add(s, f"{panel}, total", total, a.total(panel), "MW")
        for tech, written in shares.items():
            c.add(s, f"{panel}, {tech} share", written,
                  100 * a.mw(panel, f"{key} {tech}") / a.total(panel), "%")
        c.add(s, f"{panel}, tank discharge", tank_mw, a.mw(panel, f"{key} water tanks discharger"), "MW")
        c.add(s, f"{panel}, tank storage", tank_mwh, a.mwh(panel, f"{key} water tanks discharger"), "MWh")
    c.add(s, "Urban decentral heat, oil boilers and resistive heaters", "6",
          100 * a.mw(DEC, "urban decentral oil boiler", "urban decentral resistive heater") / a.total(DEC), "%")
    c.add(s, "Agricultural heat demand", "233", a.load_mw(f"{REGION} agriculture heat"), "MW")

    s = "2025 power dispatch"
    p = a.power
    c.add(s, "Load shedding in DK2", "0", a.shedding(), "MWh")
    c.add(s, "Øresund at its import limit", "77", a.hours(p[SE] > 0.99 * p[SE].max()), "% of hours")
    c.add(s, "Øresund exports", "10", a.hours(p[SE] < -1), "% of hours")
    c.add(s, "Kontek imports", "11", a.hours(p[DE] > 1), "% of hours")
    c.add(s, "Great Belt imports", "29", a.hours(p[DK1] > 1), "% of hours")
    c.add(s, "DK2 is a net importer", "96", a.hours(a.net_import > 0), "% of hours")

    s = "2025 power demand shares"
    c.add(s, "Annual power demand", "17.0", demand_shares(p)[1], "TWh")
    c.add(s, "Wind and solar", "56", a.demand_share(VRE), "%")
    c.add(s, "Offshore wind", "28", a.demand_share("Offshore wind"), "%")
    c.add(s, "CHP units", "21", a.demand_share(CHP), "%")
    c.add(s, "Net imports", "23", a.demand_share("Net imports"), "%")
    c.add(s, "Net import", "3.9", a.net(a.cables), "TWh")
    c.add(s, "Net import via Øresund", "8.7", a.net(SE), "TWh")
    c.add(s, "Net export via Kontek", "3.1", -a.net(DE), "TWh")
    c.add(s, "Net export via Great Belt", "1.6", -a.net(DK1), "TWh")
    c.add(s, "Total import", "10.8", a.supply(a.cables), "TWh")
    c.add(s, "Total export", "6.9", a.use(a.cables), "TWh")
    c.add(s, "DK2's own generation", "13.1", production_shares(p)[1], "TWh")
    c.add(s, "Wind and solar, share of generation", "73", a.production_share(VRE), "%")
    c.add(s, "CHP units, share of generation", "27", a.production_share(CHP), "%")

    s = "2025 heat"
    demand = -a.heat["Heat demand"]
    c.add(s, "Average summer demand (about)", "0.5", a.mean_gw(demand, SUMMER), "GW", 0.05)
    c.add(s, "Annual heat supply", "23.6", demand_shares(a.heat)[1], "TWh")
    for what, groups, written in [
        ("Gas boilers", "Gas boilers", "42"), ("CHP units", CHP, "29"), ("Biomass CHP", "Biomass CHP", "15"),
        ("Gas CHP", "Gas CHP", "7"), ("Waste CHP", "Waste CHP", "7"), ("Power-to-heat", P2H, "15"),
        ("Heat pumps", "Heat pumps", "11"), ("Resistive heaters", "Resistive heaters", "4"),
        ("Biomass boilers", "Biomass boilers", "10"), ("Oil boilers", "Oil boilers", "2"),
        ("CHP units and power-to-heat", CHP + P2H, "44"),
    ]:
        c.add(s, f"{what}, share of heat", written, a.demand_share(groups, "heat"), "%")


def numbers_2035_without(c, a, b):
    """a = 2025, b = 2035 without V2G."""
    s = "2035 without V2G capacities"
    thermal = b.total(EL) - b.vre_mw()
    c.add(s, "Total generation capacity, 2025", "5,578", a.total(EL), "MW")
    c.add(s, "Total generation capacity", "14,661", b.total(EL), "MW")
    c.add(s, "Wind and solar capacity", "12,518", b.vre_mw(), "MW")
    c.add(s, "Wind and solar, share of capacity", "85", 100 * b.vre_mw() / b.total(EL), "%")
    c.add(s, "Wind and solar, share of capacity, 2025", "62", 100 * a.vre_mw() / a.total(EL), "%")
    c.add(s, "Onshore wind, 2025", "675", a.mw(EL, "onwind"), "MW")
    c.add(s, "Onshore wind", "6,564", b.mw(EL, "onwind"), "MW")
    c.add(s, "Rooftop solar, 2025", "626", a.mw(EL, "solar rooftop"), "MW")
    c.add(s, "Rooftop solar", "3,820", b.mw(EL, "solar rooftop"), "MW")
    g = b.n.generators
    c.add(s, "Rooftop solar, share of its potential", "100",
          100 * g.p_nom[f"{REGION} 0 solar rooftop"] / g.p_nom_max[f"{REGION} 0 solar rooftop"], "%")
    c.add(s, "Onshore wind, share of its potential", "41",
          100 * g.p_nom[f"{REGION} 0 onwind"] / g.p_nom_max[f"{REGION} 0 onwind"], "%")
    c.add(s, "Thermal capacity", "2,143", thermal, "MW")
    c.add(s, "Thermal, share of capacity, 2025", "38", 100 * (1 - a.vre_mw() / a.total(EL)), "%")
    c.add(s, "Thermal, share of capacity", "15", 100 * thermal / b.total(EL), "%")
    c.add(s, "Battery, discharge", "190", b.mw(EL, "battery discharger"), "MW")
    c.add(s, "Battery, storage", "1.3", b.mwh(EL, "battery discharger") / 1e3, "GWh")
    c.add(s, "CO2 budget, share of 1990 emissions", "25", 100 * b.n.meta["co2_budget"]["2035"], "%")

    hp, rh = "urban central air heat pump", "urban central resistive heater"
    c.add(s, "Urban central heat, total", "10,512", b.total(DH), "MW")
    c.add(s, "Urban central heat, total, 2025", "7,277", a.total(DH), "MW")
    c.add(s, "Heat pumps, 2025", "169", a.mw(DH, hp), "MW")
    c.add(s, "Heat pumps", "2,692", b.mw(DH, hp), "MW")
    c.add(s, "Heat pumps, share of capacity", "26", 100 * b.mw(DH, hp) / b.total(DH), "%")
    c.add(s, "Resistive heaters, 2025", "482", a.mw(DH, rh), "MW")
    c.add(s, "Resistive heaters", "1,129", b.mw(DH, rh), "MW")
    c.add(s, "Power-to-heat, share of capacity", "36", 100 * b.mw(DH, hp, rh) / b.total(DH), "%")
    c.add(s, "Power-to-heat, share of capacity, 2025", "9", 100 * a.mw(DH, hp, rh) / a.total(DH), "%")
    c.add(s, "Waste heat from electrolysis and Fischer-Tropsch", "66",
          b.mw(DH, "H2 Electrolysis", "Fischer-Tropsch"), "MW")
    c.add(s, "Water pits, storage, 2025", "45", a.mwh(DH, "urban central water pits discharger") / 1e3, "GWh")
    c.add(s, "Water pits, storage", "300", b.mwh(DH, "urban central water pits discharger") / 1e3, "GWh")
    c.add(s, "Water pits, discharge", "13.3", b.mw(DH, "urban central water pits discharger") / 1e3, "GW")
    for panel, key, total, total_2025, shares, tank_mw, tank_mwh in [
        (DEC, "urban decentral", "2,068", "3,113", {"air heat pump": "77", "gas boiler": "23"}, "2,240", "336"),
        (RUR, "rural", "753", "1,136", {"air heat pump": "53", "gas boiler": "47"}, "563", "84"),
    ]:
        c.add(s, f"{panel}, total", total, b.total(panel), "MW")
        c.add(s, f"{panel}, total, 2025", total_2025, a.total(panel), "MW")
        for tech, written in shares.items():
            c.add(s, f"{panel}, {tech} share", written,
                  100 * b.mw(panel, f"{key} {tech}") / b.total(panel), "%")
        c.add(s, f"{panel}, tank discharge", tank_mw, b.mw(panel, f"{key} water tanks discharger"), "MW")
        c.add(s, f"{panel}, tank storage", tank_mwh, b.mwh(panel, f"{key} water tanks discharger"), "MWh")
    c.add(s, "Agricultural heat demand", "233", b.load_mw(f"{REGION} agriculture heat"), "MW")

    s = "2035 without V2G power dispatch"
    p = b.power
    onshore = p["Onshore wind"]
    c.add(s, "Load shedding in DK2", "0", b.shedding(), "MWh")
    c.add(s, "Onshore wind, winter average", "4.6", b.mean_gw(onshore, WINTER), "GW")
    c.add(s, "Onshore wind, summer average", "1.7", b.mean_gw(onshore, SUMMER), "GW")
    c.add(s, "Waste CHP, 2025", "0.52", a.supply("Waste CHP"), "TWh")
    c.add(s, "Waste CHP", "0.19", b.supply("Waste CHP"), "TWh")
    c.add(s, "Waste disposed of without energy recovery", "50", b.waste_without_energy(), "%")
    c.add(s, "Waste disposed of without energy recovery, 2025", "12", a.waste_without_energy(), "%")
    c.add(s, "DK2 is a net importer, 2025", "96", a.hours(a.net_import > 0), "% of hours")
    c.add(s, "DK2 is a net exporter", "61", b.hours(b.net_import < 0), "% of hours")
    c.add(s, "Øresund exports", "61", b.hours(p[SE] < -1), "% of hours")
    c.add(s, "Wind generation in hours with export to Sweden", "4.9", b.wind[p[SE] < -1].mean() / 1e3, "GW")
    c.add(s, "Wind generation in hours with import from Sweden", "1.4", b.wind[p[SE] > 1].mean() / 1e3, "GW")
    c.add(s, "Export to Sweden when wind exceeds 5 GW", "98",
          100 * (p[SE][b.wind > 5000] < -1).mean(), "% of hours")
    c.add(s, "Annual power demand, 2025", "17.0", demand_shares(a.power)[1], "TWh")
    c.add(s, "Annual power demand", "30.8", demand_shares(p)[1], "TWh")
    c.add(s, "Power-to-heat", "6.8", b.use(P2H), "TWh")
    c.add(s, "Power-to-heat, 2025", "1.9", a.use(P2H), "TWh")
    c.add(s, "Power-to-heat, share of demand", "22", 100 * b.use(P2H) / demand_shares(p)[1], "%")
    c.add(s, "Hydrogen production", "5.0", b.use("Hydrogen"), "TWh")
    c.add(s, "EV charging", "3.5", b.use("EV charging"), "TWh")
    c.add(s, "EV charging, 2025", "0.8", a.use("EV charging"), "TWh")
    available, unused = b.curtailed("onwind")
    c.add(s, "Onshore wind curtailed", "6.8", 100 * unused / available, "%")

    s = "2035 without V2G hydrogen"
    use, price = b.electrolysis_use(), b.price
    c.add(s, "CO2 price in the dispatch, 2025", "100.5", a.co2_price(), "EUR/t")
    c.add(s, "CO2 price in the dispatch", "668", b.co2_price(), "EUR/t")
    c.add(s, "Hours with a price below 60 EUR/MWh", "60", b.hours(price <= 60), "% of hours")
    c.add(s, "Electrolysis use above 150 EUR/MWh", "0", use[price > 150].mean(), "% of capacity")
    c.add(s, "Fischer-Tropsch minimum load", "50",
          100 * b.n.links.p_min_pu[f"{REGION} Fischer-Tropsch"], "% of capacity")

    s = "2035 without V2G power generation shares"
    c.add(s, "DK2's own generation", "37.3", production_shares(p)[1], "TWh")
    c.add(s, "Wind and solar", "98", b.production_share(VRE), "%")
    c.add(s, "Wind and solar, 2025", "73", a.production_share(VRE), "%")
    c.add(s, "Onshore wind", "70.6", b.production_share("Onshore wind"), "%")
    c.add(s, "Solar power", "14.5", b.production_share("Solar"), "%")
    c.add(s, "Offshore wind", "12.7", b.production_share("Offshore wind"), "%")
    c.add(s, "CHP units", "2", b.production_share(CHP), "%")
    c.add(s, "CHP units, 2025", "27", a.production_share(CHP), "%")
    c.add(s, "Net export", "6.5", -b.net(b.cables), "TWh")
    c.add(s, "Net import, 2025", "3.9", a.net(a.cables), "TWh")
    c.add(s, "Net export via Øresund", "4.3", -b.net(SE), "TWh")
    c.add(s, "Net export via Kontek", "1.7", -b.net(DE), "TWh")
    c.add(s, "Net export via Great Belt", "0.5", -b.net(DK1), "TWh")
    c.add(s, "DK2 is a net importer", "39", b.hours(b.net_import > 0), "% of hours")

    s = "2035 without V2G heat dispatch"
    demand = -b.heat["Heat demand"]
    c.add(s, "Average summer demand (about)", "0.5", b.mean_gw(demand, SUMMER), "GW", 0.05)
    c.add(s, "Average winter demand", "4.9", b.mean_gw(demand, WINTER), "GW")
    c.add(s, "Heat pumps", "15.9", b.supply("Heat pumps", "heat"), "TWh")
    c.add(s, "Heat pumps, 2025", "2.7", a.supply("Heat pumps", "heat"), "TWh")
    c.add(s, "Gas boilers, 2025", "10.0", a.supply("Gas boilers", "heat"), "TWh")
    c.add(s, "Gas boilers", "3.4", b.supply("Gas boilers", "heat"), "TWh")
    c.add(s, "Thermal storage", "4.0", b.supply("Thermal storage", "heat"), "TWh")
    c.add(s, "Thermal storage, 2025", "1.2", a.supply("Thermal storage", "heat"), "TWh")
    vented = -b.n.generators_t.p[f"{REGION} urban central heat vent"].sum() / 1e6
    c.add(s, "Vented heat, share of annual demand", "0.6", 100 * vented / (demand.sum() / 1e6), "%")

    s = "2035 without V2G heat demand shares"
    c.add(s, "Annual heat supply", "23.6", demand_shares(b.heat)[1], "TWh")
    for what, groups, written, written_2025 in [
        ("Power-to-heat", P2H, "75", "15"), ("Heat pumps", "Heat pumps", "67", None),
        ("Resistive heaters", "Resistive heaters", "8", None), ("Gas boilers", "Gas boilers", "14", "42"),
        ("CHP units", CHP, "7", "29"), ("Biomass CHP", "Biomass CHP", "5", None),
        ("Waste CHP", "Waste CHP", "3", None), ("Other", "Other", "2", None),
        ("CHP units and power-to-heat", CHP + P2H, "82", "44"),
    ]:
        c.add(s, what, written, b.demand_share(groups, "heat"), "%")
        if written_2025:
            c.add(s, f"{what}, 2025", written_2025, a.demand_share(groups, "heat"), "%")


def numbers_2035_with(c, b, v):
    """b = 2035 without V2G, v = 2035 with V2G."""
    s = "2035 with V2G"
    v2g = v.power[helpers.V2G_GROUP]
    c.add(s, "V2G discharge capacity", "3,033", v.mw(EL, "V2G"), "MW")
    c.add(s, "Battery without V2G, discharge", "190", b.mw(EL, "battery discharger"), "MW")
    c.add(s, "Battery without V2G, storage", "1.3", b.mwh(EL, "battery discharger") / 1e3, "GWh")
    c.add(s, "Battery with V2G", "0", v.mw(EL, "battery discharger"), "MW")
    c.add(s, "Onshore wind without V2G", "6,564", b.mw(EL, "onwind"), "MW")
    c.add(s, "Onshore wind", "6,793", v.mw(EL, "onwind"), "MW")
    c.add(s, "Water pits, storage", "290", v.mwh(DH, "urban central water pits discharger") / 1e3, "GWh")
    c.add(s, "Water pits, storage without V2G", "300", b.mwh(DH, "urban central water pits discharger") / 1e3, "GWh")
    c.add(s, "Hours where V2G is used", "9", v.hours(v2g > 1), "% of hours")
    c.add(s, "V2G supply", "0.44", v.supply(helpers.V2G_GROUP), "TWh")
    c.add(s, "V2G, share of total power supply", "1",
          100 * v.supply(helpers.V2G_GROUP) / v.supply(list(v.power)), "%")
    links = v.n.links
    c.add(s, "Energy lost when charging and discharging", "19",
          100 * (1 - links.efficiency[f"{REGION} BEV charger"] * links.efficiency[f"{REGION} V2G"]), "%")
    c.add(s, "V2G investment cost", "0", links.capital_cost[f"{REGION} V2G"], "EUR/MW/year")
    c.add(s, "Net export", "6.5", -v.net(v.cables), "TWh")
    c.add(s, "Hydrogen production without V2G", "5.0", b.use("Hydrogen"), "TWh")
    c.add(s, "Hydrogen production", "5.6", v.use("Hydrogen"), "TWh")
    c.add(s, "Load shedding in DK2", "0", v.shedding(), "MWh")


def main():
    parser = argparse.ArgumentParser(description="Recalculate the numbers in the thesis text.")
    parser.add_argument("--output", type=Path, default=Path("results/thesis_numbers"))
    args = parser.parse_args()
    logging.getLogger("pypsa").setLevel(logging.ERROR)

    nets = {name: Network(path) for name, path in NETWORKS.items()}
    a, b, v = nets.values()
    checks = Checks()
    numbers_2025(checks, a)
    numbers_2035_without(checks, a, b)
    numbers_2035_with(checks, b, v)

    # utf-8-sig so Excel shows Ø correctly
    args.output.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(checks.rows)
    table.to_csv(args.output / "thesis_numbers.csv", index=False, encoding="utf-8-sig")
    capacities = pd.concat({k: net.table for k, net in nets.items()}, names=["network"]).droplevel(1)
    capacities = capacities[capacities.power_MW > 0.1]   # smaller = solver noise
    capacities.round(2).to_csv(args.output / "capacities.csv", encoding="utf-8-sig")
    balance = pd.concat({(k, kind): pd.DataFrame({"supply_TWh": bal.clip(lower=0).sum() / 1e6,
                                                  "use_TWh": -bal.clip(upper=0).sum() / 1e6})
                         for k, net in nets.items()
                         for kind, bal in (("power", net.power), ("heat", net.heat))},
                        names=["network", "sector", "technology"])
    balance.round(4).to_csv(args.output / "annual_balance.csv", encoding="utf-8-sig")

    wrong = table[table.match == "NO"]
    print(f"\n{len(table)} numbers checked, {len(wrong)} do not match. Saved in {args.output}")
    if len(wrong):
        print(wrong.to_string(index=False))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
