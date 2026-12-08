"""Reference-only selection, single-value marks, percent axes and runner outputs."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import pandas as pd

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
                                     path="fixture", network_mtime=1))
    return pd.DataFrame(rows)


class ReferenceDurationTests(unittest.TestCase):
    def test_fractional_labels_do_not_round_to_zero_or_duplicate_ticks(self):
        self.assertEqual(plot.value_label(.0004), "0.0004")
        self.assertEqual(plot.value_label(1.2), "1.2")
        self.assertEqual(plot.value_label(1.), "1")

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
                                          {}, "Original small header", (2000., 17e6, 8760., plot.WEATHER),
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
                    ref = (2000., 17e6, 8760., plot.WEATHER)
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
