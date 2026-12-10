"""Reference-only selection, single-value marks, percent axes and runner outputs."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import pandas as pd

from scripts import duration_prices
from scripts import plot_reference_duration as plot


def config(campaign="interconnector", output_root="unused"):
    return dict(campaign=campaign, region="DK0 0AC", output_root=output_root,
                variants={v: {} for v in ["2025", "2035_wo_V2G", "2035_w_V2G"]},
                weather_years={y: {} for y in ["2013-2014", "1965-1966"]},
                durations_hours=[1, 24, 168, 720, 2160],
                interconnectors={k: {} for k in ["se", "de", "dk1"]},
                fuels=["oil", "gas", "biomass"], reductions=[.33, .66, 1.],
                plotting={})


def sample():
    rows = []
    for variant, year, value in [("2025", "2013-2014", 25.),
                                  ("2035_wo_V2G", "2013-2014", 999.),
                                  ("2025", "1965-1966", 888.)]:
        for kind in plot.fuel.KINDS:
            for case in [plot.BASE, "se", "oil_33pct"]:
                for duration in [24, 720]:
                    rows.append(dict(variant=variant, weather_year=year, kind=kind,
                                     case=case, duration_hours=duration, peak_MW=value,
                                     ens_MWh=value * 100, shedding_hours=2,
                                     event_start=pd.Timestamp("2013-12-01"),
                                     event_end=pd.Timestamp("2013-12-01") + pd.Timedelta(hours=duration),
                                     path=f"fixture_{case}", network_mtime=1))
    return pd.DataFrame(rows)


def fake_prices(table, region, cache_csv):
    """No outage: 50 EUR/MWh (1 d), 80 (30 d). Outage: +10 electricity, -20 heat."""
    rows = []
    for r in table.drop_duplicates(duration_prices.PRICE_KEY).itertuples():
        base, out = {24: 50., 720: 80.}[r.duration_hours], not r.path.endswith(plot.BASE)
        rows.append((r.path, r.network_mtime, str(r.event_start), str(r.event_end),
                     base + 10 * out, base - 20 * out, 0, 0))
    return pd.DataFrame(rows, columns=duration_prices.PRICE_COLS)


class ReferenceDurationTests(unittest.TestCase):
    def test_price_change_uses_no_outage_price_of_same_duration(self):
        table = sample().query("variant == '2025' and weather_year == '2013-2014'")
        out = plot.add_prices(table, fake_prices(table, None, None))
        se = out[out.case.eq("se")].set_index(["kind", "duration_hours"])
        self.assertEqual(se.at[("electricity", 24), "price_change"], 10.)
        self.assertEqual(se.at[("electricity", 24), "price_change_pct"], 20.)
        self.assertEqual(se.at[("electricity", 720), "price_change_pct"], 12.5)
        self.assertEqual(se.at[("district_heat", 720), "price_change"], -20.)
        self.assertTrue(out[out.case.eq(plot.BASE)].price_change.eq(0).all())

    def test_price_panel_labels_and_negative_changes(self):
        table = sample().query("variant == '2025' and weather_year == '2013-2014'")
        out = plot.add_prices(table, fake_prices(table, None, None))
        for kind, label in [("electricity", "+10\n(+20%)"), ("district_heat", "-20\n(-40%)")]:
            fig = plot.plot_reference(out[out.kind.eq(kind)], kind, [plot.BASE, "oil_33pct"],
                                      [24, 720], {}, "t", (2000., 17e6, 8760., plot.WEATHER),
                                      fuel_campaign=True)
            base, cut = fig.axes[6:8]
            self.assertIn(label, [t.get_text() for t in cut.texts])
            self.assertIn("1 d: 50", base.texts[0].get_text())
            self.assertEqual(len(base.collections), 0)
            self.assertEqual(cut.get_ylim()[0] < 0, kind == "district_heat")
            self.assertEqual(len(fig.axes), 11)  # eight panels + three percent axes
            plt.close(fig)

    def test_price_cache_avoids_reloading_networks(self):
        table = sample().query("variant == '2025' and weather_year == '2013-2014'")
        values = dict(electricity=1., district_heat=2., electricity_hours_replaced=0,
                      district_heat_hours_replaced=0)
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(duration_prices.pypsa, "Network") as network, \
             patch.object(duration_prices, "average_prices", return_value=values):
            csv = Path(tmp) / "prices.csv"
            first = plot.collect_prices(table, "DK0 0AC", csv)
            self.assertEqual(network.call_count, 3)  # once per network, not per window
            second = plot.collect_prices(table, "DK0 0AC", csv)
            self.assertEqual(network.call_count, 3)
            pd.testing.assert_frame_equal(first, second)

    def test_fractional_labels_do_not_round_to_zero_or_duplicate_ticks(self):
        self.assertEqual(plot.value_label(.0004), "0.0004")
        self.assertEqual(plot.value_label(1.2), "1.2")
        self.assertEqual(plot.value_label(1.), "1")

    def test_price_cache_is_shared_and_kept(self):
        table = sample().query("variant == '2025' and weather_year == '2013-2014'")
        values = dict(electricity=1., district_heat=2., electricity_hours_replaced=0,
                      district_heat_hours_replaced=0)
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(duration_prices.pypsa, "Network") as network, \
             patch.object(duration_prices, "average_prices", return_value=values):
            csv = Path(tmp) / "new_folder/prices.csv"
            plot.collect_prices(table, "DK0 0AC", csv)
            plot.collect_prices(table[table.case.eq("se")], "DK0 0AC", csv)  # a subset
            self.assertEqual(len(pd.read_csv(csv)), 6)                       # drops nothing
            plot.collect_prices(table.assign(network_mtime=2), "DK0 0AC", csv)  # files changed
            self.assertEqual(network.call_count, 6)
            self.assertEqual(set(pd.read_csv(csv).network_mtime), {2})

    def test_price_change_is_paired_per_network_and_weather_year(self):
        rows = []
        for variant, year, base, out in [("2025", "a", 50., 60.), ("2025", "b", 80., 70.),
                                         ("2035", "a", 20., 25.)]:
            for case, price in [(plot.BASE, base), ("se", out)]:
                rows.append(dict(variant=variant, weather_year=year, case=case, duration_hours=24,
                                 path=f"{variant}{year}{case}", network_mtime=1, value=price,
                                 event_start="2013-12-01", event_end="2013-12-02"))
        table = pd.DataFrame(rows)
        key = table[duration_prices.PRICE_KEY].copy()
        for c in ("event_start", "event_end"):
            key[c] = key[c].map(lambda t: str(pd.Timestamp(t)))
        prices = key.assign(electricity=table.value, district_heat=0., electricity_hours_replaced=0,
                            district_heat_hours_replaced=0)
        out = plot.add_prices(table, prices)
        self.assertEqual(out[out.case.eq("se")].price_change.tolist(), [10., -10., 5.])

    def test_price_panel_in_spread_plots(self):
        rows = []
        for year, change in [("2013-2014", 10.), ("1965-1966", -30.)]:
            for case in [plot.BASE, "se", "oil_100pct"]:
                for hours in [24, 720]:
                    price = 60. + (year == "1965-1966") * 20 + (case != plot.BASE) * change
                    rows.append(dict(weather_year=year, case=case, duration_hours=hours, peak_MW=5.,
                                     ens_MWh=100., shedding_hours=2, price=price,
                                     price_change=(case != plot.BASE) * change))
        table, years = pd.DataFrame(rows), ["2013-2014", "1965-1966"]
        for log in [True, False]:
            figs = [plot.interconnector.plot_variant(table, years, [plot.BASE, "se"], [24, 720], {},
                                                     "t", share_ref=(1., 1e6, 8760., 10., "y"), log=log)]
            figs += [plot.fuel.plot_kind(table, kind, years, [plot.BASE, "oil_100pct"], [24, 720], {},
                                         "t", share_ref=(10., 1e6, 8760., "y"), log=log)
                     for kind in plot.fuel.KINDS]
            for fig in figs:
                self.assertEqual(len(fig.axes), 11)   # 4 rows x 2 columns + three percent axes
                base, case = fig.axes[6:8]
                self.assertEqual(case.get_yscale(), "linear")
                self.assertLess(case.get_ylim()[0], -30)
                self.assertGreater(case.get_ylim()[1], 10)
                self.assertEqual(len(base.collections), 0)
                self.assertIn("30 d: 60–80", base.texts[0].get_text())
                self.assertEqual([t.get_text() for t in case.get_xticklabels()], ["1 d", "30 d"])
                fig.canvas.draw()
                plt.close(fig)

    def test_bar_labels_have_no_decimals_unless_small(self):
        for value, text in [(0, "0"), (1234.56, "1,235"), (300., "300"), (10.4, "10"), (9.96, "10"),
                            (9.04, "9"), (1.25, "1.2"), (.998, "1"), (.126, "0.13"), (.5, "0.5"),
                            (.0004, "<0.01")]:
            self.assertEqual(plot.bar_label(value), text)
        for value, text in [(0, "0"), (35.2, "+35"), (2.34, "+2.3"), (-20., "-20"), (-.05, "-0.05")]:
            self.assertEqual(plot.bar_label(value, signed=True), text)

    def test_selection_does_not_mutate_shared_config(self):
        cfg = config()
        before = deepcopy(cfg)
        selected = plot.reference_config(cfg)
        self.assertEqual(list(selected["variants"]), ["2025"])
        self.assertEqual(list(selected["weather_years"]), ["2013-2014"])
        self.assertEqual(cfg, before)
        del cfg["variants"]["2025"]
        with self.assertRaisesRegex(ValueError, "require 2025"):
            plot.reference_config(cfg)

    def test_marks_linear_axes_and_small_header(self):
        for is_fuel in [False, True]:
            with self.subTest(fuel=is_fuel):
                table = sample().query("variant == '2025' and weather_year == '2013-2014' and kind == 'electricity'")
                case = "oil_33pct" if is_fuel else "se"
                table = table[table.case.isin([plot.BASE, case])].copy()
                table.loc[table.case.eq(case) & table.duration_hours.eq(24), "peak_MW"] = 0.
                fig = plot.plot_reference(table, "electricity", [plot.BASE, case], [24, 168, 720],
                                          {}, "Original small header",
                                          (2000., 17e6, 8760., plot.WEATHER) if is_fuel else
                                          (1000., 17e6, 8760., 2000., plot.WEATHER),  # firm, ..., peak demand
                                          fuel_campaign=is_fuel)
                self.assertEqual(fig._suptitle.get_fontsize(), 10.5)
                self.assertTrue(all(ax.get_yscale() == "linear" for ax in fig.axes))
                base, disrupted = fig.axes[:2]
                self.assertEqual(len(base.lines), 1)  # repeated baseline only once
                self.assertEqual(len(disrupted.lines), 2)
                self.assertTrue(all(line.get_ydata()[0] == 0 for line in disrupted.lines))
                self.assertEqual(disrupted.lines[0].get_ydata().tolist(), [0., 0.])
                self.assertEqual([len(c.get_offsets()) for c in disrupted.collections], [1, 1, 1])
                self.assertEqual(disrupted.collections[-1].get_offsets()[0, 0], 1.)  # missing 168h
                self.assertEqual(len(fig.axes), 9)  # six metric panels + three percent axes
                self.assertAlmostEqual(fig.axes[-3].get_ylim()[1], fig.axes[0].get_ylim()[1] / 2000 * 100)
                legend = [text.get_text() for text in fig.legends[0].get_texts()]
                self.assertEqual(legend, ["2013-2014 (reference)", "zero to value", "not solved"])
                fig.canvas.draw()
                plt.close(fig)

    def test_pipeline_all_cases_durations_and_separate_caches(self):
        for campaign in ["interconnector", "fuel"]:
            with self.subTest(campaign=campaign), tempfile.TemporaryDirectory() as tmp:
                cfg = config(campaign, tmp)
                is_fuel = campaign == "fuel"
                module = plot.fuel if is_fuel else plot.interconnector
                data = sample()
                if not is_fuel:
                    data = data.loc[data.kind.eq("electricity")].drop(columns="kind")
                shared = Path(tmp) / campaign / "plots/duration_spread"
                shared.mkdir(parents=True)
                prefix = "fuel_duration_spread" if is_fuel else "duration_spread"
                cache = shared / f"{prefix}_DK2.csv"
                cache.write_text("existing shared cache", encoding="utf-8")
                calls = []

                def collect(selected, region, noise, path):
                    self.assertEqual(list(selected["variants"]), ["2025"])
                    self.assertEqual(list(selected["weather_years"]), ["2013-2014"])
                    self.assertEqual(path, cache)
                    return data

                def references(table, year, region, noise, path):
                    self.assertEqual(set(table.variant), {"2025"})
                    self.assertEqual(set(table.weather_year), {"2013-2014"})
                    self.assertEqual(path.parent.name, "reference_duration")
                    ref = ((2000., 17e6, 8760., plot.WEATHER) if is_fuel else
                           (1000., 17e6, 8760., 2000., plot.WEATHER))
                    return ({("2025", k): ref for k in plot.fuel.KINDS} if is_fuel else {"2025": ref})

                def render(table, kind, cases, durations, *args, **kwargs):
                    self.assertEqual(set(table.variant), {"2025"})
                    self.assertEqual(set(table.weather_year), {"2013-2014"})
                    self.assertEqual(durations, [1, 24, 168, 720, 2160])
                    self.assertEqual(len(cases), 10 if is_fuel else 8)
                    calls.append(kind)
                    return plt.figure(figsize=(2, 1))

                with patch.object(plot, "load_config", return_value={"disruption": cfg}), \
                     patch.object(module, "collect", side_effect=collect), \
                     patch.object(module, "references", side_effect=references), \
                     patch.object(plot, "collect_prices", side_effect=fake_prices), \
                     patch.object(plot, "plot_reference", side_effect=render):
                    plot.main()
                directory = shared.parent / "reference_duration"
                self.assertEqual(calls, list(plot.fuel.KINDS) if is_fuel else ["electricity"])
                self.assertEqual(len(list(directory.glob("*.png"))), 2 if is_fuel else 1)
                self.assertEqual(len(list(directory.glob("*.svg"))), 2 if is_fuel else 1)
                self.assertEqual(cache.read_text(encoding="utf-8"), "existing shared cache")

    def test_no_solved_runs_is_an_explicit_failure(self):
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(plot, "load_config", return_value={"disruption": config(output_root=tmp)}), \
             patch.object(plot.interconnector, "collect", return_value=pd.DataFrame()):
            with self.assertRaisesRegex(FileNotFoundError, "No solved interconnector runs"):
                plot.main()


if __name__ == "__main__":
    unittest.main()
