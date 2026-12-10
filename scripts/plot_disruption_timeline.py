"""Clean fuel/interconnector timing overview: 2025, reference weather 2013-2014.

Reads the baseline event_windows.csv only; no solved outage networks are loaded.
Run with the common disruption config (or no arguments). Outputs PNG/SVG and
the plotted windows as CSV under <output_root>/base_cases/plots/timeline/.
"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.analyse_disruption_windows import select_campaign_windows
from scripts.disruption_plot_helpers import duration_label, load_config

VARIANT = "2025"
WEATHER = "2013-2014"
START = pd.Timestamp("2013-07-01")
STOP = pd.Timestamp("2014-07-01")
COLORS = {"fuel": "#cc3333", "interconnector": "#0072B2"}


def load_windows(cfg):
    path = Path(cfg["output_root"]) / "base_cases" / VARIANT / WEATHER / "event_windows.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing timing table: {path}; run baseline timing analysis first.")
    table = pd.read_csv(path, dtype={"variant": str, "weather_year": str})
    for column, expected in (("variant", VARIANT), ("weather_year", WEATHER)):
        if column not in table or not table[column].eq(expected).all():
            raise ValueError(f"Timing table must contain only {column}={expected}: {path}")
    windows = pd.concat([
        select_campaign_windows(table, campaign, cfg["durations_hours"])
        for campaign in COLORS
    ], ignore_index=True)
    for column in ("start", "end"):
        windows[column] = pd.to_datetime(windows[column], errors="raise")
        if windows[column].dt.tz is not None or windows[column].isna().any():
            raise ValueError("Event bounds must be finite, timezone-naive model timestamps.")
    expected = pd.to_timedelta(windows.duration_hours, unit="h")
    if not windows.end.sub(windows.start).eq(expected).all():
        raise ValueError("Event bounds disagree with duration_hours (end must be exclusive).")
    if windows.start.lt(START).any() or windows.end.gt(STOP).any():
        raise ValueError("Event bounds fall outside the reference weather year.")
    return windows.sort_values(["campaign", "duration_hours"]).reset_index(drop=True)


def plot_timeline(windows):
    durations = sorted(windows.duration_hours.unique())
    positions = {h: len(durations) - 1 - i for i, h in enumerate(durations)}
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 11,
                         "figure.autolayout": False}):
        fig, ax = plt.subplots(figsize=(15, 4.7))
        fig.subplots_adjust(left=.105, right=.98, bottom=.12, top=.97)
        for campaign, color in COLORS.items():
            offset = .14 if campaign == "fuel" else -.14
            for row in windows.loc[windows.campaign.eq(campaign)].itertuples():
                y = positions[row.duration_hours] + offset
                dates = [row.start]
                if row.duration_hours > 1:
                    dates.append(row.end)
                    ax.plot(dates, [y, y], color=color, lw=2.3, zorder=3)
                ax.scatter(dates, [y] * len(dates), s=35, color=color,
                           edgecolor="white", linewidth=.65, zorder=4)
        ax.set_yticks([positions[h] for h in durations], [duration_label(h) for h in durations])
        ax.set_ylabel("Disruption duration", labelpad=16)
        ax.set_ylim(-.5, len(durations) - .5)
        ax.set_xlim(START, STOP)
        ax.set_xticks(pd.date_range(START, STOP, freq="MS", inclusive="left"))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        ax.grid(axis="x", color="#e6e6e6", lw=.8)
        for y in positions.values():
            ax.axhline(y, color="#f0f0f0", lw=.7, zorder=0)
        ax.tick_params(axis="both", length=0, pad=10)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#888888")
    return fig


def main(*config_paths):
    cfg = load_config(config_paths or ["config/config.disruption_common.yaml"])["disruption"]
    windows = load_windows(cfg)
    directory = Path(cfg["output_root"]) / "base_cases" / "plots" / "timeline"
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"disruption_timeline_{VARIANT}_{WEATHER}"
    fig = plot_timeline(windows)
    try:
        for extension in ("png", "svg"):
            path = directory / f"{stem}.{extension}"
            fig.savefig(path, dpi=200, facecolor="white")
            print(f"wrote {path}")
    finally:
        plt.close(fig)
    path = directory / f"{stem}.csv"
    windows.to_csv(path, index=False)
    print(f"wrote {path}")


if __name__ == "__main__":
    main(*sys.argv[1:])
