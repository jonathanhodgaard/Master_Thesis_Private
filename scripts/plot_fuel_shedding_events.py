# SPDX-License-Identifier: MIT
"""How long do the shedding events last in the fuel campaign? One figure per fuel case
and kind (electricity, district heat), all weather years pooled.

The fuel-campaign version of plot_shedding_events.py (which stays as it is for the
interconnector campaign; this script imports its event finding and drawing). Standalone
(not part of the Snakemake workflow), network variant disruption.default_variant (2025).
A shedding event = a run of consecutive hours with DK2 shedding (above
plotting.shed_noise_mw) anywhere in the whole simulated year; any hour without shedding
ends it. Two panels, x = event length (hours):
  top     share of the case's shedding hours that fall in events of that length,
          stacked by weather year (all years pooled = 100 %); the number above each bar
          is the number of events of that length, all years pooled
  bottom  one dot per event: peak shedding in the event (MW)
  kinds   electricity: the low-voltage load-shedding generator (all electricity uses)
          district heat: the load-shedding generator on the urban central heat bus
          (rural and urban decentral heat are left out, as in the other fuel plots)
Cases: plotting.fuel_shedding_events.cases (default: every fuel at the
plotting.fuel_duration_spread.focus_pct cut, default 100 = oil, gas and biomass -100 %).
Event durations: plotting.fuel_shedding_events.duration_hours (default 2160 h = 90 days).
Within a kind and duration, all figures share their axes, so the fuels compare directly.

Hourly shedding comes from the cache of plot_fuel_duration_boxes.py (same folders);
networks not in it are read and added. Run from the repository root, config files merged
in order (common file first)::

    python scripts/plot_fuel_shedding_events.py config/config.disruption_common.yaml config/config.fuel_disruption.yaml

Output: {output_root}/fuel/plots/shedding_events/
    fuel_shedding_events_<label>_<kind>_<variant>_<case>_<hours>h.png
    fuel_shedding_events_<label>_<variant>.csv     one row per event and kind
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.disruption_plot_helpers import (  # noqa: E402
    BASE, YEAR_COLORS, case_label, duration_label, load_config, ordered_years,
)
from scripts.plot_fuel_duration_boxes import CONFIGS, collect  # noqa: E402
from scripts.plot_fuel_duration_spread import KINDS  # noqa: E402
from scripts.plot_shedding_events import events_plot, find_events, length_bins, needs_log  # noqa: E402

DEFAULT_HOURS = [2160]
PEAK_LABELS = {"electricity": "peak missing capacity\nin the event (MW)",
               "district_heat": "peak missing district heat\nin the event (MW)"}


def main(*config_paths):
    cfg = load_config(config_paths or CONFIGS)["disruption"]
    if cfg["campaign"] != "fuel":
        raise ValueError("Load config.fuel_disruption.yaml after the common config.")
    opts = cfg.get("plotting", {})
    region, label = opts.get("region", "DK0 0AC"), opts.get("region_label", "DK2")
    noise = float(opts.get("shed_noise_mw", 0.1))
    labels = opts.get("case_labels") or {}
    ev_opts = opts.get("fuel_shedding_events") or {}
    focus_pct = int((opts.get("fuel_duration_spread") or {}).get("focus_pct", 100))
    durations = [int(h) for h in (ev_opts.get("duration_hours") or DEFAULT_HOURS)]
    variant = str(cfg["default_variant"])
    years = ordered_years(cfg)
    colors = {y: YEAR_COLORS[i % len(YEAR_COLORS)] for i, y in enumerate(years)}
    plots = Path(cfg["output_root"]) / cfg["campaign"] / "plots"
    cache = plots / "duration_boxes" / f"fuel_duration_boxes_{label}_{variant}"   # shared cache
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
    stems = [c for c in dict.fromkeys(runs.case) if c != BASE]
    wanted = [str(c) for c in ev_opts.get("cases") or
              [c for c in stems if c.endswith(f"_{focus_pct}pct")]]
    cases = [c for c in stems if c in wanted]
    if not cases:
        print(f"none of the cases {wanted} is solved yet for {variant}")
        return

    events = pd.concat(
        [find_events(runs, hourly[hourly.kind == kind], h).assign(kind=kind)
         for kind in KINDS for h in durations], ignore_index=True)
    events = events[events.case.isin(cases)]
    events.to_csv(fig_dir / f"fuel_shedding_events_{label}_{variant}.csv", index=False)
    for kind, (_, _, title_kind, what) in KINDS.items():
        ev_kind = events[events.kind == kind]
        max_peak = float(ev_kind.peak_MW.max()) if len(ev_kind) else 1.0   # same MW axis per kind
        for hours in durations:
            # x-axis and share axis shared by all cases of this kind and duration
            dur = ev_kind[ev_kind.duration_hours == hours]
            max_len = int(dur.length_h.max()) if len(dur) else 1
            edges = length_bins(max_len)
            max_share = max([1.0] + [
                float(np.histogram(g.length_h, bins=edges, weights=g.length_h)[0].max()
                      / g.length_h.sum() * 100) for _, g in dur.groupby("case")])
            for case in cases:
                solved = runs[(runs.case == case) & (runs.duration_hours == hours)]
                if solved.empty:
                    continue
                ev = dur[dur.case == case]
                title = (f"{case_label(case, labels)}, {duration_label(hours)} fuel cut: "
                         f"{what} events, {title_kind} in {label}, whole year, {variant} "
                         f"[{solved.weather_year.nunique()}/{len(years)} weather years solved]")
                # a log x-axis figure always gets a linear companion (suffix _linear)
                for linear in ([False, True] if needs_log(max_len) else [False]):
                    fig = events_plot(ev, years, colors, max_len, max_share, max_peak, title,
                                      what=what, peak_label=PEAK_LABELS[kind], linear=linear)
                    png = fig_dir / (f"fuel_shedding_events_{label}_{kind}_{variant}_{case}_"
                                     f"{hours}h{'_linear' if linear else ''}.png")
                    fig.savefig(png, dpi=200, bbox_inches="tight")
                    plt.close(fig)
                    print(f"wrote {png}")


if __name__ == "__main__":
    main(*sys.argv[1:])
