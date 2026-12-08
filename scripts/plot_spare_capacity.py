# SPDX-License-Identifier: MIT
"""Spare electricity capacity in DK2: how close is each hour to load shedding?

Standalone (not part of the Snakemake workflow). The worst case only: network variant
disruption.default_variant (2025), or --variant, all three interconnectors out for 3 months
(plotting.spare_capacity.case / .duration_hours, default se_de_dk1 / 2160 h), every
weather year. One figure per weather year (electricity only, MW of electricity that
could be added in DK2):

  _zoom    hourly, the 14 days inside that year's 90-day event window with the most DK2
           load shedding (without shedding: the 14 days with the least firm local spare
           capacity in the event)
The hourly CSV covers the same 14 days.
The runner's spare step calls this script for every configured network variant.

Stacked areas, bottom up:
  local plants   capacity x availability - production, electricity output
                 (CHPs, oil, waste, biomass power, gas turbines, ...)
  storage        V2G / battery discharge, limited by power AND by the energy stored
                 above the next required minimum (EVs must be 80 % charged at a fixed hour
                 at 06:00 every day; that level plus the driving until then is reserved).
                 Recharging in between is ignored.
  wind & solar   available - produced (curtailment), hatched: not firm
Room on the interconnectors (import capacity - net import, per cable; 0 while a cable is
out; includes stopping an export) is NOT drawn: it is cable room, not available power
(the neighbour may be short itself, and the model already used every import that was
worth it). It stays in the hourly CSV.
Dark blue line: low-voltage conversion headroom = distribution-grid capacity (high -> low
voltage) - its flow. At 0 the low-voltage side (households, EVs, heat pumps) cannot get
more power even when there is spare capacity on the high-voltage side.
Below 0: load shedding (MW, hatched).

Upper bounds: fuel limits (biomass allowance, waste arrivals), CHP heat coupling, ramping and whether a
neighbour actually has power to export are ignored. The cable losses are not deducted.

Reads the event windows (event_windows.csv) and the case's network_solved.nc per weather
year. Run from the repository root, config files merged in order (common file first)::

    python scripts/plot_spare_capacity.py config/config.disruption_common.yaml config/config.interconnector_disruption.yaml

Output: {output_root}/interconnector/plots/spare_capacity/
    spare_capacity_<label>_<variant>_<case>_<weather_year>_zoom.png and _hourly.csv
"""
import re
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pypsa

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.outage_helpers import (  # noqa: E402
    INTERCONNECTOR_NAMES, POWER_RULES, build_colors, missing_demand, region_balance,
)
from scripts.disruption_plot_helpers import (  # noqa: E402
    CONFIGS, event_cells, load_config, worst_window,
)

MODEL_START_YEAR = 2013          # snapshots are always July 2013 - June 2014
DEFAULT_CASE, DEFAULT_HOURS = "se_de_dk1", 2160
LV_LABEL = "Low-voltage conversion headroom"
LV_COLOR = "#0b3c8c"   # dark blue: apart from wind (light blue, hatched) and shedding (red)
SHED_COLOR, SHED_EDGE = "#dd2e23", "#8b1a14"
STORAGE_CARRIERS = r"V2G|battery discharger"
NOT_PRODUCERS = r"distribution grid|heat pump|^DC$|^AC$"
FIRM_ORDER = ["Biomass CHP", "Gas CHP", "Waste CHP", "Biomass power", "Oil", "Gas turbines",
              "Coal", "Nuclear", "Hydro", "Hydrogen", "Other"]
STORAGE_ORDER = ["EV discharging (V2G)", "Battery"]
VRES_ORDER = ["Offshore wind", "Onshore wind", "Solar"]


def group(carrier):
    for pattern, g in POWER_RULES:
        if re.search(pattern, carrier):
            return g
    return "Other"


def dense(n, c, attr):
    return n.get_switchable_as_dense(c, attr)


def free_energy(n, bus, e_min_all):
    # MWh in the stores on `bus` that could be discharged now (within one hour) without
    # missing the NEXT required minimum level (EVs: 80 % at 06:00 every day) after the
    # loads on that bus (driving) until then. Recharging in between is ignored.
    st = n.stores.index[n.stores.bus == bus]
    e = n.stores_t.e[st].sum(axis=1).values
    e_min = e_min_all[st].sum(axis=1).values
    loads = n.loads.index[n.loads.bus == bus]
    cum = n.loads_t.p.reindex(columns=loads, fill_value=0.0).sum(axis=1).cumsum().values
    pos = np.arange(len(e))
    req = np.where(e_min > 0, pos, len(e))
    nxt = np.minimum.accumulate(req[::-1])[::-1]          # next hour with a minimum level
    j = np.minimum(nxt, len(e) - 1)
    need = np.where(nxt < len(e), e_min[j] + cum[j] - cum, 0.0)
    return pd.Series(np.clip(e - need, 0.0, None), index=n.snapshots)


def spare_capacity(n, region):
    # hourly spare electricity output (MW) per group, LV headroom and load shedding
    buses = n.buses.index[(n.buses.location == region) & n.buses.carrier.isin(["AC", "low voltage"])]
    cols = {}

    def add(name, s):
        cols[name] = cols.get(name, 0.0) + s.clip(lower=0)

    # generators (wind, solar; load shedding excluded)
    gens = n.generators.index[n.generators.bus.isin(buses)
                              & ~n.generators.carrier.str.contains("load-shedding")]
    avail = dense(n, "Generator", "p_max_pu")[gens] * n.generators.loc[gens, "p_nom_opt"]
    for g in gens:
        add(group(n.generators.at[g, "carrier"]), avail[g] - n.generators_t.p[g])

    # links that deliver electricity to the region (bus1): plants and storage dischargers
    L = n.links
    into = L.index[L.bus1.isin(buses) & ~L.bus0.isin(buses)
                   & ~L.carrier.str.contains(NOT_PRODUCERS) & (L.p_nom_opt > 0)]
    pmax, eff = dense(n, "Link", "p_max_pu"), dense(n, "Link", "efficiency")
    p0 = n.links_t.p0
    e_min_all = dense(n, "Store", "e_min_pu") * n.stores.e_nom_opt
    for k in into:
        head = (L.at[k, "p_nom_opt"] * pmax[k] - p0[k]).clip(lower=0)   # input side
        if re.search(STORAGE_CARRIERS, L.at[k, "carrier"]):
            head = np.minimum(head, free_energy(n, L.at[k, "bus0"], e_min_all))
        add(group(L.at[k, "carrier"]), head * eff[k])

    # interconnectors: import capacity - net import (+ = room for more import)
    ac = region
    for (r, far), name in INTERCONNECTOR_NAMES.items():
        if r != region:
            continue
        cap, net_in = 0.0, 0.0
        lines = n.lines.index[((n.lines.bus0 == ac) & (n.lines.bus1 == far))
                              | ((n.lines.bus1 == ac) & (n.lines.bus0 == far))]
        smax = dense(n, "Line", "s_max_pu")
        for l in lines:
            cap = cap + n.lines.at[l, "s_nom_opt"] * smax[l]
            sign = -1 if n.lines.at[l, "bus0"] == ac else 1   # p0 > 0 = flow bus0 -> bus1
            net_in = net_in + sign * n.lines_t.p0[l]
        dc = L.index[(L.carrier == "DC") & (((L.bus0 == far) & (L.bus1 == ac))
                                           | ((L.bus0 == ac) & (L.bus1 == far)))]
        for k in dc:
            if L.at[k, "bus1"] == ac:   # this direction imports
                cap = cap + L.at[k, "p_nom_opt"] * pmax[k] * eff[k]
                net_in = net_in + p0[k] * eff[k]
            else:                        # this direction exports
                net_in = net_in - p0[k]
        if len(lines) or len(dc):
            cols[name] = (cap - net_in).clip(lower=0)

    spare = pd.DataFrame(cols, index=n.snapshots)
    spare = spare.loc[:, spare.max() > 1.0]   # drop groups that never have 1 MW spare

    # low-voltage conversion headroom (high -> low voltage, output side)
    dist = L.index[(L.carrier == "electricity distribution grid") & L.bus0.isin(buses)
                   & (n.buses.loc[L.bus1, "carrier"].values == "low voltage")]
    lv = sum((L.at[k, "p_nom_opt"] * pmax[k] - p0[k]).clip(lower=0) * eff[k] for k in dist)
    shed = missing_demand(region_balance(n, region, "power")).shed_MW
    return spare, pd.Series(lv, index=n.snapshots, name=LV_LABEL), shed


IC_LABEL = "+ room on interconnectors (not guaranteed)"
IC_COLOR = "#7f7f7f"


def ordered(spare):
    # stacked local groups only; interconnectors are drawn as a line (interconnector_room)
    return [c for c in FIRM_ORDER + STORAGE_ORDER + VRES_ORDER if c in spare]


def interconnector_room(spare):
    ics = [c for c in INTERCONNECTOR_NAMES.values() if c in spare]
    return spare[ics].sum(axis=1)


def firm_local(spare):
    return spare[[c for c in spare if c in FIRM_ORDER + STORAGE_ORDER]].sum(axis=1)


def zoom_window(spare, shed, start, end, days=14):
    """[first hour, last hour] of the `days` days inside the event [start, end) with the
    most load shedding; without shedding the days with the least firm local spare
    capacity (helpers.worst_window, fallback = minus the firm spare capacity)."""
    tight = -firm_local(spare)
    tight = tight - tight.min()   # >= 0, largest where the least firm capacity is spare
    begin, stop = worst_window(shed, start, end, fallback=tight, days=days)
    return begin, stop - pd.Timedelta(hours=1)


def draw(ax, spare, lv, shed, colors, steps, lv_lw=1.8):
    order = ordered(spare)
    x = spare.index
    bottom = np.zeros(len(x))
    kw_step = dict(step="post") if steps else {}
    for c in order:
        top = bottom + spare[c].values
        hatch = "////" if c in VRES_ORDER else None
        ax.fill_between(x, bottom, top, color=colors.get(c, "#bdbdbd"), lw=0, label=c,
                        alpha=0.55 if c not in FIRM_ORDER + STORAGE_ORDER else 0.95,
                        hatch=hatch, edgecolor="white" if hatch else None, **kw_step)
        bottom = top
    # room on the interconnectors is not drawn (only in the hourly CSV)
    ax.fill_between(x, 0, -shed.values, color=SHED_COLOR, hatch="////", edgecolor=SHED_EDGE,
                    lw=0, label="Load shedding (below 0)", **kw_step)
    ax.plot(x, lv.values, color=LV_COLOR, lw=lv_lw, label=LV_LABEL,
            drawstyle="steps-post" if steps else "default")
    ax.axhline(0, color="#4d4d4d", lw=0.8)
    ax.set_ylabel("spare electricity capacity in DK2 (MW)")
    ax.grid(axis="y", color="#e0e0e0", lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.1), ncol=4, frameon=False, fontsize=9)


def shifted(obj, offset):
    out = obj.copy()
    out.index = out.index + pd.DateOffset(years=offset)
    return out


def plot_zoom(spare, lv, shed, colors, offset, window, note="hourly"):
    sl = slice(*window)
    s, l, h = (shifted(o.loc[sl], offset) for o in (spare, lv, shed))
    fig, ax = plt.subplots(figsize=(14, 5.5), constrained_layout=True)
    draw(ax, s, l, h, colors, steps=False)
    ax.set_xlim(s.index[0], s.index[-1])
    loc = mdates.DayLocator()
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    ax.text(1.0, 1.01, note, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8, color="#4d4d4d")   # above the axes: clear of the lines
    return fig


def main(*config_paths, variant=None):
    cfg = load_config(config_paths or CONFIGS)["disruption"]
    if cfg["campaign"] != "interconnector":
        raise ValueError("Load config.interconnector_disruption.yaml after the common config.")
    opts = cfg.get("plotting", {})
    region, label = opts.get("region", "DK0 0AC"), opts.get("region_label", "DK2")
    sc = opts.get("spare_capacity") or {}
    case, hours = sc.get("case", DEFAULT_CASE), int(sc.get("duration_hours", DEFAULT_HOURS))
    variant = str(variant or cfg["default_variant"])
    if variant not in map(str, cfg["variants"]):
        raise ValueError(f"Unknown variant: {variant}")
    d = Path(cfg["output_root"]) / cfg["campaign"] / "plots" / "spare_capacity"
    d.mkdir(parents=True, exist_ok=True)
    for cell in event_cells(cfg):
        if cell["variant"] != variant or cell["hours"] != hours:
            continue
        year, path = cell["year"], cell["paths"].get(case)
        if path is None:
            raise ValueError(f"Unknown case {case!r} for {hours} h outages.")
        if not path.exists():
            print(f"not solved yet: {path}")
            continue
        offset = int(year[:4]) - MODEL_START_YEAR
        print(f"loading {path}")
        n = pypsa.Network(path)
        colors = build_colors(n)
        spare, lv, shed = spare_capacity(n, region)
        window = zoom_window(spare, shed, cell["start"], cell["end"])
        stem = d / f"spare_capacity_{label}_{variant}_{case}_{hours}h_{year}"
        sl = slice(*window)
        pd.concat([spare.loc[sl], lv.loc[sl], shed.loc[sl].rename("Load shedding")], axis=1) \
            .round(1).to_csv(f"{stem}_hourly.csv", index_label="model_snapshot")
        shift = pd.DateOffset(years=offset)
        note = (f"hourly, worst 14 days of the {hours // 24}-day outage "
                f"({cell['start'] + shift:%d %b %Y} – "
                f"{cell['end'] - pd.Timedelta(hours=1) + shift:%d %b %Y})\n"
                f"load shedding in these 14 days: {shed.loc[sl].sum():,.0f} MWh")
        fig = plot_zoom(spare, lv, shed, colors, offset, window, note)
        fig.savefig(f"{stem}_zoom.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {stem}_zoom.png, zoom {window[0]:%Y-%m-%d} (model date)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("configs", nargs="*")
    parser.add_argument("--variant", help="Network variant (otherwise disruption.default_variant)")
    args = parser.parse_args()
    main(*args.configs, variant=args.variant)
