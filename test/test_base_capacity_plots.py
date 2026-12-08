"""Capacity accounting checks: CHP ports, reverse heat pumps and cloned tanks."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import pandas as pd
import pypsa

from scripts import plot_base_capacities as plots


def example_network():
    n = pypsa.Network()
    n.set_snapshots(pd.date_range("2025-01-01", periods=2, freq="h"))
    n.snapshot_weightings.loc[:, "generators"] = [1., 3.]
    for bus, carrier, location in [
        ("ac", "AC", "dk2"), ("lv", "low voltage", "dk2"),
        ("central", "urban central heat", "dk2"),
        ("rural", "rural heat", "dk2"), ("household", "rural heat", "dk2"),
        ("gas", "gas", "dk2"), ("tank", "rural water tanks", "dk2"),
        ("battery", "battery", "dk2"), ("ev", "EV battery", "dk2"),
        ("remote", "AC", "elsewhere"),
    ]:
        n.add("Bus", bus, carrier=carrier, location=location)
    n.add("Generator", "solar", bus="lv", carrier="solar rooftop", p_nom=90.)
    n.add("Generator", "remote solar", bus="remote", carrier="solar", p_nom=999.)
    n.add("Generator", "heat vent", bus="central", carrier="urban central heat vent", p_nom=900., sign=-1.)
    n.add("Generator", "shedding", bus="ac", carrier="load-shedding", p_nom=999.)
    n.add("Link", "chp", carrier="gas CHP", bus0="gas", bus1="ac", bus2="central",
          p_nom=100., efficiency=[.4, .6], efficiency2=.45)
    n.add("Link", "hp", carrier="rural air heat pump", bus0="household", bus1="lv",
          p_nom=80., efficiency=[.3, .4], p_min_pu=[-1., -1.], p_max_pu=0.)
    n.add("Link", "boiler", carrier="rural gas boiler", bus0="gas", bus1="household",
          p_nom=100., efficiency=.9)
    n.add("Link", "delivery", carrier="household heat delivery", bus0="household", bus1="rural", p_nom=1000.)
    n.add("Link", "grid", carrier="electricity distribution grid", bus0="ac", bus1="lv", p_nom=500.)
    n.add("Link", "dc", carrier="DC", bus0="remote", bus1="ac", p_nom=999.)
    n.add("Link", "charger", carrier="rural water tanks charger", bus0="household", bus1="tank", p_nom=100.)
    for name, power in [("discharge 1", 20.), ("discharge 2", 30.)]:
        n.add("Link", name, carrier="rural water tanks discharger", bus0="tank", bus1="household", p_nom=power, efficiency=.95)
    n.add("Link", "battery out", carrier="battery discharger", bus0="battery", bus1="ac", p_nom=60., efficiency=.9)
    n.add("Link", "v2g", carrier="V2G", bus0="ev", bus1="lv", p_nom=80., efficiency=.9)
    for name, bus, carrier, energy in [("tank", "tank", "rural water tanks", 10000.),
                                       ("battery", "battery", "battery", 200.),
                                       ("ev", "ev", "EV battery", 300.),
                                       ("gas", "gas", "gas", 99999.)]:
        n.add("Store", name, bus=bus, carrier=carrier, e_nom=energy)
    n.add("StorageUnit", "hydro", bus="ac", carrier="hydro", p_nom=15., max_hours=4.)
    for component in (n.generators, n.links, n.storage_units):
        component["p_nom_opt"] = component.p_nom
    n.stores["e_nom_opt"] = n.stores.e_nom
    return n


class CapacityAccountingTests(unittest.TestCase):
    def test_output_ports_household_buses_and_storage(self):
        table, extra = plots.collect_capacities(example_network(), "dk2")
        rows = table.set_index(["panel", "carrier"])
        self.assertAlmostEqual(rows.at[("Electricity", "gas CHP"), "power_MW"], 55.)
        self.assertAlmostEqual(rows.at[("Urban central heat", "gas CHP"), "power_MW"], 45.)
        self.assertEqual(rows.at[("Rural heat", "rural air heat pump"), "power_MW"], 80.)
        self.assertEqual(rows.at[("Rural heat", "rural gas boiler"), "power_MW"], 90.)
        self.assertEqual(rows.at[("Electricity", "solar rooftop"), "power_MW"], 90.)
        tank = rows.loc[("Rural heat", "rural water tanks discharger")]
        self.assertEqual(tank.power_MW, 47.5)
        self.assertEqual(tank.energy_MWh, 10000.)  # same tank, two discharge Links
        self.assertTrue(tank.storage)
        self.assertEqual(rows.at[("Electricity", "V2G"), "power_MW"], 72.)
        self.assertEqual(rows.at[("Electricity", "V2G"), "energy_MWh"], 300.)
        self.assertEqual(rows.at[("Electricity", "battery discharger"), "energy_MWh"], 200.)
        self.assertEqual(rows.at[("Electricity", "hydro"), "energy_MWh"], 60.)
        self.assertEqual(len(table), 9)  # transfers, sinks, imports, charging excluded
        self.assertTrue(extra.empty)  # fuel inventories are not plotted storage

    def test_zero_optimised_power_and_ev_energy_without_v2g(self):
        n = example_network()
        n.links.at["v2g", "p_nom_opt"] = 0.
        table, extra = plots.collect_capacities(n, "dk2")
        self.assertNotIn("V2G", set(table.carrier))
        self.assertEqual(extra.carrier.tolist(), ["EV battery"])
        self.assertEqual(extra.energy_MWh.tolist(), [300.])
        n.links = n.links.drop(columns="p_nom_opt")
        table, _ = plots.collect_capacities(n, "dk2")
        self.assertIn("V2G", set(table.carrier))  # nominal fallback for files without _opt

    def test_synthesis_heat_is_not_storage_and_forward_heat_pump(self):
        n = example_network()
        n.add("Bus", "hydrogen", carrier="H2", location="dk2")
        n.add("Store", "h2", bus="hydrogen", carrier="H2 Store", e_nom=100.)
        n.stores.at["h2", "e_nom_opt"] = 100.
        n.add("Link", "synthesis", bus0="hydrogen", bus1="gas", bus2="central",
              carrier="Fischer-Tropsch", p_nom=100., efficiency=.8, efficiency2=.1)
        n.add("Link", "forward hp", bus0="lv", bus1="central", carrier="central air heat pump",
              p_nom=20., efficiency=[2., 4.])
        n.links.loc[["synthesis", "forward hp"], "p_nom_opt"] = [100., 20.]
        table, _ = plots.collect_capacities(n, "dk2")
        rows = table.set_index(["panel", "carrier"])
        self.assertFalse(rows.at[("Urban central heat", "Fischer-Tropsch"), "storage"])
        self.assertEqual(rows.at[("Urban central heat", "central air heat pump"), "power_MW"], 70.)

    def test_exports_for_each_configured_base_network(self):
        n = example_network()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "base.nc"
            base.touch()
            variants = {v: {"base_network": str(base)} for v in plots.VARIANT_LABELS}
            cfg = {"region": "dk2", "variants": variants, "output_root": str(root),
                   "plotting": {"region_label": "DK2"}}
            with patch.object(plots, "load_config", return_value={"disruption": cfg}), \
                 patch.object(plots.pypsa, "Network", return_value=n) as load:
                plots.main([])
            self.assertEqual(load.call_count, 3)
            directory = root / "base_cases/plots/capacities"
            self.assertEqual(len(list(directory.glob("*.png"))), 3)
            self.assertEqual(len(list(directory.glob("*.svg"))), 3)
            self.assertEqual(len(list(directory.glob("base_capacities*.csv"))), 3)
        self.assertEqual(plt.get_fignums(), [])


if __name__ == "__main__":
    unittest.main()
