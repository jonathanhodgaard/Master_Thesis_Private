"""Validate timing inputs and exercise standalone PNG/SVG/CSV generation."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import pandas as pd

from scripts.analyse_disruption_windows import TIMING_METRICS
from scripts import plot_disruption_timeline as plot


class TimelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cfg = {"output_root": self.tmp.name, "durations_hours": [1, 24, 168, 720, 2160]}
        self.path = Path(self.tmp.name) / "base_cases/2025/2013-2014/event_windows.csv"
        self.path.parent.mkdir(parents=True)
        rows = []
        for campaign, metric in TIMING_METRICS.items():
            for h in self.cfg["durations_hours"]:
                start = pd.Timestamp("2013-12-01 03:00")
                rows.append(dict(variant="2025", weather_year="2013-2014", campaign=campaign,
                                 timing_metric=metric, duration_hours=h, start=start,
                                 end=start + pd.Timedelta(hours=h)))
        self.table = pd.DataFrame(rows)

    def save(self):
        self.table.to_csv(self.path, index=False)

    def test_real_windows_roundtrip_and_clean_render(self):
        self.save()
        windows = plot.load_windows(self.cfg)
        fig = plot.plot_timeline(windows)
        try:
            ax = fig.axes[0]
            self.assertFalse(fig.texts)
            self.assertEqual(ax.get_title(), "")
            self.assertEqual(ax.get_xlabel(), "")
            self.assertIsNone(ax.get_legend())
            self.assertFalse(fig.legends)
            # Each campaign has one start dot for 1 h; two dots for every longer event.
            self.assertEqual([len(c.get_offsets()) for c in ax.collections], [1, 2, 2, 2, 2] * 2)
            self.assertEqual(len(ax.get_xticks()), 12)
        finally:
            plt.close(fig)
        with patch.object(plot, "load_config", return_value={"disruption": self.cfg}):
            plot.main()
        directory = Path(self.tmp.name) / "base_cases/plots/timeline"
        for suffix in ("png", "svg", "csv"):
            target = directory / f"disruption_timeline_2025_2013-2014.{suffix}"
            self.assertGreater(target.stat().st_size, 100)
        saved = pd.read_csv(directory / "disruption_timeline_2025_2013-2014.csv")
        self.assertEqual(len(saved), 10)
        self.assertEqual(set(saved.timing_metric), set(TIMING_METRICS.values()))

    def test_missing_and_obsolete_data_fail(self):
        with self.assertRaisesRegex(FileNotFoundError, "Missing timing table"):
            plot.load_windows(self.cfg)
        self.table.loc[self.table.campaign.eq("fuel"), "timing_metric"] = "obsolete"
        self.save()
        with self.assertRaisesRegex(ValueError, "old timing metric"):
            plot.load_windows(self.cfg)

    def test_missing_campaign_and_wrong_bounds_fail(self):
        original = self.table.copy()
        self.table = original[original.campaign.eq("fuel")]
        self.save()
        with self.assertRaisesRegex(ValueError, "old timing metric"):
            plot.load_windows(self.cfg)
        self.table = original.copy()
        self.table.loc[0, "end"] += pd.Timedelta(hours=1)
        self.save()
        with self.assertRaisesRegex(ValueError, "disagree with duration"):
            plot.load_windows(self.cfg)
        self.table = original.copy()
        self.table["start"] -= pd.Timedelta(days=365)
        self.table["end"] -= pd.Timedelta(days=365)
        self.save()
        with self.assertRaisesRegex(ValueError, "outside the reference"):
            plot.load_windows(self.cfg)


if __name__ == "__main__":
    unittest.main()
