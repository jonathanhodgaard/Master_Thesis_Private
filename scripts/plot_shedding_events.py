# SPDX-License-Identifier: MIT
"""How long do the load-shedding events last? One figure for the worst case (all three
cables out for 90 days), all weather years pooled.

The shedding-events plot of plot_disruption_spread.py (archived), now per outage duration.
Standalone (not part of the Snakemake workflow), interconnector campaign, network variant
disruption.default_variant (2025). A shedding event = a run of consecutive hours with DK2
electricity load shedding (above plotting.shed_noise_mw) anywhere in the whole simulated
year; any hour without shedding ends it. Two panels, x = event length (hours):
  top     share of the case's shedding hours that fall in events of that length,
          stacked by weather year (all years pooled = 100 %); the number above each bar
          is the number of events of that length, all years pooled
          weather-year legend below the figure
  bottom  one dot per event: peak missing capacity in the event (MW)
Cases: plotting.shedding_events.cases (default se_de_dk1 = all three cables out).
Outage durations: plotting.shedding_events.duration_hours (default 2160 h = 90 days).
With more cases or durations, all figures share their axes, so they compare directly.

Hourly shedding comes from the cache of plot_duration_boxes.py (same folders); networks
not in it are read and added. Run from the repository root, config files merged in order
(common file first)::

    python scripts/plot_shedding_events.py config/config.disruption_common.yaml config/config.interconnector_disruption.yaml

Output: {output_root}/interconnector/plots/shedding_events/
    shedding_events_<label>_<variant>_<case>_<hours>h.png
    shedding_events_<label>_<variant>_<case>_<hours>h_linear.png   only when the figure
        above has a log x-axis (events > 48 h): same bins on a linear x-axis
    shedding_events_<label>_<variant>.csv     one row per event
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.disruption_plot_helpers import (  # noqa: E402
    BASE, CONFIGS, YEAR_COLORS, case_label, duration_label, load_config, ordered_years,
)
from scripts.plot_duration_boxes import collect  # noqa: E402
from scripts.plot_duration_spread import DEFAULT_FOCUS  # noqa: E402

DEFAULT_HOURS = [2160]
DEFAULT_CASES = [DEFAULT_FOCUS]   # se_de_dk1: all three cables out
EVENT_COLS = ["weather_year", "case", "duration_hours", "start", "length_h", "peak_MW"]


def find_events(runs, hourly, hours):
    """One row per shedding event of the runs with outage duration `hours` (no baseline)."""
    shed = {p: g for p, g in hourly.groupby("path")}
    out = []
    for r in runs[(runs.duration_hours == hours) & (runs.case != BASE)].itertuples():
        g = shed.get(r.path)
        if g is None or g.empty:
            continue
        g = g.assign(t=pd.to_datetime(g.snapshot)).sort_values("t")
        run_id = g.t.diff().ne(pd.Timedelta(hours=1)).cumsum().to_numpy()
        e = g.assign(run=run_id).groupby("run").agg(
            start=("t", "first"), length_h=("shed_MW", "size"), peak_MW=("shed_MW", "max"))
        out.append(e.assign(weather_year=r.weather_year, case=r.case, duration_hours=hours))
    return (pd.concat(out, ignore_index=True)[EVENT_COLS] if out
            else pd.DataFrame(columns=EVENT_COLS))


LINEAR_MAX = 48   # longest event (h) still drawn with one bar per hour on a linear axis


def length_bins(max_len):
    """Bin edges [lo, hi) of event lengths: one bin per hour up to LINEAR_MAX, else
    1, 2, 3, 4 h, then about 1.5x steps (whole days from 2 days on), log x-axis."""
    if max_len <= LINEAR_MAX:
        return np.arange(1, max_len + 2)
    edges, e = [1, 2, 3, 4], 4
    while e <= max_len:
        e = int(round(e * 1.5)) if e < 24 else int(round(e * 1.5 / 24) * 24) or e + 24
        edges.append(e)
    return np.array(sorted({e for e in edges if e <= max_len} | {max_len + 1}))


def needs_log(max_len):
    """True if events_plot draws a log x-axis by default (events longer than LINEAR_MAX)."""
    return max_len > LINEAR_MAX


def events_plot(ev, years, colors, max_len, max_share, max_peak, title, what="load shedding",
                peak_label="peak missing capacity\nin the event (MW)", linear=False):
    """Two panels, all weather years pooled, x = event length (h):
    top    = share of the case's shedding hours in events of that length, stacked by year
             (events up to LINEAR_MAX h: one bar per hour; longer: binned, log x-axis);
             number above a bar = events in that length bin, all years
    bottom = one dot per event: peak missing MW
    legend (weather years) below the figure
    linear=True: same bins, but a linear x-axis (the companion of a log figure).
    """
    total_h = ev.length_h.sum()
    edges = length_bins(max_len)
    binned = needs_log(max_len)
    log = binned and not linear
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True, constrained_layout=True,
                                   gridspec_kw={"height_ratios": [1, 1.3]})
    bottom = np.zeros(len(edges) - 1)
    rng = np.random.default_rng(0)
    for year in years:
        e = ev[ev.weather_year == year]
        if e.empty:
            continue
        hours = np.histogram(e.length_h, bins=edges, weights=e.length_h)[0]
        share = hours / total_h * 100
        if binned:   # bars span their bin (log or linear axis)
            ax1.bar(edges[:-1], share, bottom=bottom, width=np.diff(edges) * 0.9,
                    align="edge", color=colors[year], label=year, edgecolor="white", lw=0.4)
            x = (e.length_h * np.exp(rng.uniform(-0.06, 0.06, len(e))) if log
                 else e.length_h + rng.uniform(-0.18, 0.18, len(e)))
        else:
            ax1.bar(edges[:-1], share, bottom=bottom, width=0.8, color=colors[year],
                    label=year, edgecolor="white", lw=0.4)
            x = e.length_h + rng.uniform(-0.18, 0.18, len(e))
        bottom += share
        ax2.scatter(x, e.peak_MW, s=26, color=colors[year], alpha=0.8, edgecolor="white",
                    lw=0.6, zorder=3)
    counts = np.histogram(ev.length_h, bins=edges)[0]
    if log:   # middle of the bar (bars span 90 % of their bin, log axis)
        x_mid = np.sqrt(edges[:-1] * (edges[:-1] + np.diff(edges) * 0.9))
    elif binned:   # middle of the bar on a linear axis
        x_mid = edges[:-1] + np.diff(edges) * 0.45
    else:
        x_mid = edges[:-1].astype(float)
    for x, top, n in zip(x_mid, bottom, counts):   # number of events above each bar
        if n > 0:
            ax1.annotate(f"{n:,}", (x, top), xytext=(0, 2), textcoords="offset points",
                         ha="center", va="bottom", fontsize=7.5, color="#1a1a1a")
    if ev.empty:
        for ax in (ax1, ax2):
            ax.text(0.5, 0.5, f"no {what} in any weather year", transform=ax.transAxes,
                    ha="center", va="center", color="#8a8a8a")
    else:   # summary under the title, so it never sits on the bars
        title += (f"\n{len(ev)} events, {int(total_h):,} h of shedding, "
                  f"{ev.weather_year.nunique()} weather year(s) with shedding, pooled; "
                  "number above a bar = events of that length (all years)")
    ax1.set_ylabel("share of shedding hours\n(%)")
    ax1.set_ylim(0, max_share * 1.18)   # room for the event counts above the bars
    ax2.set_ylabel(peak_label)
    ax2.set_ylim(0, max_peak * 1.1)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    if log:
        ax2.set_xscale("log")
        ticks = [t for t in (1, 2, 4, 6, 12, 24, 48, 168, 336, 720, 2160)
                 if t <= max_len + 1]
        ax2.set_xticks(ticks, [f"{t:,}" for t in ticks])
        ax2.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax2.set_xlim(0.9, edges[-1] * 1.05)
        ax2.set_xlabel(f"event length (consecutive hours with {what}, log scale; "
                       "bars: grouped lengths)")
    elif binned:
        ax2.set_xlabel(f"event length (consecutive hours with {what}, linear scale; "
                       "bars: grouped lengths)")
        ax2.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=15))
        ax2.set_xlim(0, edges[-1] * 1.02)
    else:
        ax2.set_xlabel(f"event length (consecutive hours with {what})")
        if max_len <= 30:
            ax2.set_xticks(edges[:-1])
        else:
            ax2.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=15))
        ax2.set_xlim(0.4, max_len + 0.6)
    for ax in (ax1, ax2):
        ax.grid(axis="y", color="#e0e0e0", lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[y]) for y in years]
    fig.legend(handles, list(years), loc="outside lower center", ncol=min(len(years), 7),
               frameon=False, fontsize=9, title="weather year", title_fontsize=9)
    ax1.set_title(title, fontsize=10)
    return fig


def main(*config_paths):
    cfg = load_config(config_paths or CONFIGS)["disruption"]
    if cfg["campaign"] != "interconnector":
        raise ValueError("Load config.interconnector_disruption.yaml after the common config.")
    opts = cfg.get("plotting", {})
    region, label = opts.get("region", "DK0 0AC"), opts.get("region_label", "DK2")
    noise = float(opts.get("shed_noise_mw", 0.1))
    labels = opts.get("case_labels") or {}
    ev_opts = opts.get("shedding_events") or {}
    durations = [int(h) for h in (ev_opts.get("duration_hours") or DEFAULT_HOURS)]
    wanted = [str(c) for c in (ev_opts.get("cases") or DEFAULT_CASES)]
    variant = str(cfg["default_variant"])
    years = ordered_years(cfg)
    colors = {y: YEAR_COLORS[i % len(YEAR_COLORS)] for i, y in enumerate(years)}
    plots = Path(cfg["output_root"]) / cfg["campaign"] / "plots"
    cache = plots / "duration_boxes" / f"duration_boxes_{label}_{variant}"   # shared cache
    cache.parent.mkdir(parents=True, exist_ok=True)
    fig_dir = plots / "shedding_events"
    fig_dir.mkdir(parents=True, exist_ok=True)

    runs, hourly = collect(cfg, variant, region, noise, Path(f"{cache}_runs.csv"),
                           Path(f"{cache}_hourly.csv"))
    if runs.empty:
        print(f"nothing solved yet for {variant}")
        return
    runs.to_csv(f"{cache}_runs.csv", index=False)
    hourly.to_csv(f"{cache}_hourly.csv", index=False)
    events = pd.concat([find_events(runs, hourly, h) for h in durations], ignore_index=True)
    events = events[events.case.isin(wanted)]
    events.to_csv(fig_dir / f"shedding_events_{label}_{variant}.csv", index=False)
    cases = [c for c in dict.fromkeys(runs.case) if c in wanted]
    if not cases:
        print(f"none of the cases {wanted} is solved yet for {variant}")
        return
    max_peak = float(events.peak_MW.max()) if len(events) else 1.0   # same MW axis everywhere
    for hours in durations:
        # x-axis and share axis shared by all cases of this outage duration
        dur = events[events.duration_hours == hours]
        max_len = int(dur.length_h.max()) if len(dur) else 1
        edges = length_bins(max_len)
        max_share = max([1.0] + [
            float(np.histogram(g.length_h, bins=edges, weights=g.length_h)[0].max()
                  / g.length_h.sum() * 100) for _, g in dur.groupby("case")])
        for case in cases:
            solved = runs[(runs.case == case) & (runs.duration_hours == hours)]
            if solved.empty:
                continue
            ev = events[(events.case == case) & (events.duration_hours == hours)]
            title = (f"{case_label(case, labels)}, {duration_label(hours)} outage: load-shedding "
                     f"events in {label} over the whole year, {variant} "
                     f"[{solved.weather_year.nunique()}/{len(years)} weather years solved]")
            # a log x-axis figure always gets a linear companion (suffix _linear)
            for linear in ([False, True] if needs_log(max_len) else [False]):
                fig = events_plot(ev, years, colors, max_len, max_share, max_peak, title,
                                  linear=linear)
                png = fig_dir / (f"shedding_events_{label}_{variant}_{case}_{hours}h"
                                 f"{'_linear' if linear else ''}.png")
                fig.savefig(png, dpi=200, bbox_inches="tight")
                plt.close(fig)
                print(f"wrote {png}")


if __name__ == "__main__":
    main(*sys.argv[1:])
