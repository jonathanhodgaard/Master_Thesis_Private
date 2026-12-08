# SPDX-License-Identifier: MIT
"""Spare capacity in DK2 during the worst fuel shortages: how close is each hour to
shedding, for electricity and for district heating?

The fuel-campaign version of plot_spare_capacity.py. Standalone (not part of the
Snakemake workflow). Network variant disruption.default_variant (2025), or --variant, each fuel cut by
100 % for 90 days (plotting.fuel_spare_capacity.reduction_pct / .duration_hours, default
100 / 2160), every weather year. Two figures per weather year, three panels each (oil,
gas, biomass), shared y-axis, all three on the SAME 14 days: the 14 days inside the event
with the most shedding of that kind summed over the three fuel cases (without shedding:
the least firm spare capacity summed over them). Electricity and district heat pick their
windows separately.
The runner's fuelspare step calls this script for every configured network variant.

  electricity     as plot_spare_capacity.py: spare output of local plants, storage
                  (V2G/battery, limited by the energy stored), curtailed wind/solar
                  (hatched, not firm); dark blue = low-voltage conversion headroom;
                  below 0 = load shedding. Room on the interconnectors is not drawn
                  (hourly CSV only).
  district_heat   heat the plants on DK2's urban central heat bus could still add:
                  capacity x availability - use, times the efficiency to heat (CHP heat
                  output, boilers), thermal storage discharge limited by the heat stored,
                  and electric heat (heat pumps, resistive heaters in blue; hatched, not
                  firm: it needs spare electricity); below 0 = heat shedding on that bus.
The cut plants have no spare capacity during the event: the cut is in their p_max_pu.
Upper bounds: fuel limits, CHP power/heat coupling, ramping and whether spare electricity
exists for electric heat are ignored.

Reads the event windows (event_windows.csv) and the cases' network_solved.nc per weather
year. Run from the repository root, config files merged in order (common file first)::

    python scripts/plot_fuel_spare_capacity.py config/config.disruption_common.yaml config/config.fuel_disruption.yaml

Output: {output_root}/fuel/plots/spare_capacity/
    fuel_spare_capacity_<label>_<kind>_<variant>_<pct>pct_<hours>h_<weather_year>_zoom.png
    fuel_spare_capacity_<label>_<kind>_<variant>_<case>_<hours>h_<weather_year>_hourly.csv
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
from scripts.disruption_plot_helpers import (  # noqa: E402
    case_label, event_cells, load_config, worst_window,
)
from scripts.outage_helpers import HEAT_RULES, build_colors  # noqa: E402
from scripts.plot_spare_capacity import (  # noqa: E402
    FIRM_ORDER, LV_COLOR, LV_LABEL, MODEL_START_YEAR, SHED_COLOR, SHED_EDGE, STORAGE_ORDER,
    VRES_ORDER, dense, firm_local, free_energy, ordered, spare_capacity,
)

CONFIGS = ["config/config.disruption_common.yaml", "config/config.fuel_disruption.yaml"]
DEFAULT_PCT, DEFAULT_HOURS, DAYS = 100, 2160, 14
HEAT_FIRM = ["Waste CHP", "Biomass CHP", "Gas CHP", "Coal", "Oil", "Biomass boilers",
             "Gas boilers", "Oil boilers", "Thermal storage", "Other"]
HEAT_ELECTRIC = ["Heat pumps", "Resistive heaters"]
RESISTIVE_COLOR = "#2171b5"   # blue (hatched): the PyPSA-Eur colour is too pale here
KINDS = {"electricity": ("spare electricity capacity in DK2 (MW)", "Load shedding"),
         "district_heat": ("spare district heat capacity in DK2 (MW heat)", "Heat shedding")}


def heat_group(carrier):
    for pattern, g in HEAT_RULES:
        if re.search(pattern, carrier):
            return g
    return "Other"


def heat_spare(n, region, noise):
    """-> (hourly spare heat output (MW) per group on the region's urban central heat
    bus, heat shedding there (MW, hours <= noise as 0))."""
    buses = n.buses.index[(n.buses.location == region)
                          & n.buses.carrier.eq("urban central heat")]
    cols = {}

    def add(name, s):
        cols[name] = cols.get(name, 0.0) + s.clip(lower=0)

    G = n.generators
    on_bus = G.bus.isin(buses)
    shed_gens = G.index[on_bus & G.carrier.str.contains("load-shedding")]
    gens = G.index[on_bus & ~G.carrier.str.contains("load-shedding")]
    if len(gens):
        avail = dense(n, "Generator", "p_max_pu")[gens] * G.loc[gens, "p_nom_opt"]
        for g in gens:
            add(heat_group(G.at[g, "carrier"]), avail[g] - n.generators_t.p[g])

    L = n.links
    ports = sorted(int(k[3:]) for k in L.columns if re.fullmatch(r"bus\d+", k) and k != "bus0")
    pmax, p0 = dense(n, "Link", "p_max_pu"), n.links_t.p0
    e_min_all = dense(n, "Store", "e_min_pu") * n.stores.e_nom_opt
    store_bus = L.bus0.map(n.buses.carrier).fillna("").str.contains("water tanks|water pits")
    for i in ports:
        into = L.index[L[f"bus{i}"].isin(buses) & ~L.bus0.isin(buses) & (L.p_nom_opt > 0)
                       & ~L.carrier.str.contains("household heat delivery")]
        if into.empty:
            continue
        eff = dense(n, "Link", "efficiency" if i == 1 else f"efficiency{i}")
        for k in into:
            head = (L.at[k, "p_nom_opt"] * pmax[k] - p0[k]).clip(lower=0)   # input side
            if store_bus[k]:
                head = np.minimum(head, free_energy(n, L.at[k, "bus0"], e_min_all))
            add(heat_group(L.at[k, "carrier"]), head * eff[k])

    # Heat pumps are built the other way round (prepare_sector_network): bus0 = the heat
    # bus, heat delivered as NEGATIVE p0 down to p_nom * p_min_pu (< 0), electricity on
    # bus1 and the heat source on bus2. Spare heat = max output - output, in heat units.
    hps = L.index[L.bus0.isin(buses) & L.carrier.str.contains("heat pump") & (L.p_nom_opt > 0)]
    if len(hps):
        pmin = dense(n, "Link", "p_min_pu")
        for k in hps:
            add(heat_group(L.at[k, "carrier"]), p0[k] - L.at[k, "p_nom_opt"] * pmin[k])

    spare = pd.DataFrame(cols, index=n.snapshots)
    # drop groups that never have 1 MW spare; electric heat stays (0 = running flat out)
    spare = spare.loc[:, (spare.max() > 1.0) | spare.columns.isin(HEAT_ELECTRIC)]
    shed = (n.generators_t.p.reindex(columns=shed_gens, fill_value=0.0).fillna(0.0)
            .clip(lower=0).sum(axis=1))
    return spare, shed.where(shed > noise, 0.0)


def firm_spare(kind, spare):
    if kind == "electricity":
        return firm_local(spare)
    return spare[[c for c in spare if c not in HEAT_ELECTRIC]].sum(axis=1)


def common_window(kind, series, start, end, days=DAYS):
    """[first hour, last hour] of the `days` days inside the event [start, end) with the
    most shedding of this kind summed over all fuel cases (without shedding: the least
    firm spare capacity summed over the cases). series: {case: (spare, line, shed)}."""
    shed = sum(s[2] for s in series.values())
    firm = sum(firm_spare(kind, s[0]) for s in series.values())
    tight = -firm - (-firm).min()
    begin, stop = worst_window(shed, start, end, fallback=tight, days=days)
    return begin, stop - pd.Timedelta(hours=1)


def draw_panel(ax, kind, spare, line, shed, colors):
    """Stacked spare capacity (firm solid, not firm hatched), interconnector room and
    LV headroom lines (electricity only), shedding below 0."""
    if kind == "electricity":
        order, hatched, firm = ordered(spare), VRES_ORDER, FIRM_ORDER + STORAGE_ORDER
    else:
        order = [c for c in HEAT_FIRM + HEAT_ELECTRIC if c in spare]
        hatched, firm = HEAT_ELECTRIC, HEAT_FIRM
    x = spare.index
    bottom = np.zeros(len(x))
    for c in order:
        top = bottom + spare[c].values
        hatch = "////" if c in hatched else None
        color = (RESISTIVE_COLOR if kind == "district_heat" and c == "Resistive heaters"
                 else colors.get(c, "#bdbdbd"))
        ax.fill_between(x, bottom, top, color=color, lw=0, label=c,
                        alpha=0.95 if c in firm else 0.8 if color == RESISTIVE_COLOR else 0.55,
                        hatch=hatch,
                        edgecolor="white" if hatch else None)
        bottom = top
    if kind == "electricity":   # interconnector room: hourly CSV only, not drawn
        ax.plot(x, line.values, color=LV_COLOR, lw=1.8, label=LV_LABEL)
    ax.fill_between(x, 0, -shed.values, color=SHED_COLOR, hatch="////", edgecolor=SHED_EDGE,
                    lw=0, label=f"{KINDS[kind][1]} (below 0)")
    ax.axhline(0, color="#4d4d4d", lw=0.8)
    ax.grid(axis="y", color="#e0e0e0", lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_xlim(x[0], x[-1])
    loc = mdates.DayLocator()
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))


def shifted(obj, offset):
    out = obj.copy()
    out.index = out.index + pd.DateOffset(years=offset)
    return out


def main(*config_paths, variant=None):
    cfg = load_config(config_paths or CONFIGS)["disruption"]
    if cfg["campaign"] != "fuel":
        raise ValueError("Load config.fuel_disruption.yaml after the common config.")
    opts = cfg.get("plotting", {})
    region, label = opts.get("region", "DK0 0AC"), opts.get("region_label", "DK2")
    noise = float(opts.get("shed_noise_mw", 0.1))
    labels = opts.get("case_labels") or {}
    sc = opts.get("fuel_spare_capacity") or {}
    pct = int(sc.get("reduction_pct", DEFAULT_PCT))
    hours = int(sc.get("duration_hours", DEFAULT_HOURS))
    cases = [f"{fuel}_{pct}pct" for fuel in cfg["fuels"]]
    variant = str(variant or cfg["default_variant"])
    if variant not in map(str, cfg["variants"]):
        raise ValueError(f"Unknown variant: {variant}")
    d = Path(cfg["output_root"]) / cfg["campaign"] / "plots" / "spare_capacity"
    d.mkdir(parents=True, exist_ok=True)

    for cell in event_cells(cfg):
        if cell["variant"] != variant or cell["hours"] != hours:
            continue
        year = cell["year"]
        offset = int(year[:4]) - MODEL_START_YEAR
        shift = pd.DateOffset(years=offset)
        series = {kind: {} for kind in KINDS}   # kind -> case -> (spare, line, shed), whole year
        colors = {}
        for case in cases:
            path = cell["paths"].get(case)
            if path is None:
                raise ValueError(f"Unknown case {case!r} for {hours} h events.")
            if not path.exists():
                print(f"not solved yet: {path}")
                continue
            print(f"loading {path}")
            n = pypsa.Network(path)
            colors = {**build_colors(n), **colors}
            spare, lv, shed = spare_capacity(n, region)
            hspare, hshed = heat_spare(n, region, noise)
            series["electricity"][case] = (spare, lv, shed)
            series["district_heat"][case] = (hspare, None, hshed)
            del n
        if not any(series[k] for k in series):
            continue
        panels = {kind: {} for kind in KINDS}   # kind -> case -> (spare, line, shed, note)
        windows = {kind: common_window(kind, series[kind], cell["start"], cell["end"])
                   for kind in KINDS if series[kind]}
        for kind, by_case in series.items():
            win = windows.get(kind)
            for case, (s, line, h) in by_case.items():
                sl = slice(*win)
                parts = [s.loc[sl], h.loc[sl].rename(KINDS[kind][1])]
                if line is not None:
                    parts.insert(1, line.loc[sl])
                stem = d / f"fuel_spare_capacity_{label}_{kind}_{variant}_{case}_{hours}h_{year}"
                pd.concat(parts, axis=1).round(1).to_csv(f"{stem}_hourly.csv",
                                                         index_label="model_snapshot")
                note = (f"{case_label(case, labels)} · "
                        f"{KINDS[kind][1].lower()} in these {DAYS} days: {h.loc[sl].sum():,.0f} MWh")
                panels[kind][case] = (shifted(s.loc[sl], offset),
                                      None if line is None else shifted(line.loc[sl], offset),
                                      shifted(h.loc[sl], offset), note)
        if not any(panels[k] for k in panels):
            continue
        for kind, (ylabel, _) in KINDS.items():
            fig, axes = plt.subplots(len(cases), 1, figsize=(14, 4.2 * len(cases)),
                                     sharey=True, constrained_layout=True, squeeze=False)
            handles = {}
            for ax, case in zip(axes[:, 0], cases):
                if case not in panels[kind]:
                    ax.text(0.5, 0.5, f"{case_label(case, labels)}: not solved",
                            transform=ax.transAxes, ha="center", va="center", color="#8a8a8a")
                    ax.set_xticks([])
                    continue
                s, line, h, note = panels[kind][case]
                draw_panel(ax, kind, s, line, h, colors)
                ax.set_title(note, fontsize=9, loc="left")
                ax.set_ylabel(ylabel, fontsize=9)
                handles.update({lab: hd for hd, lab in zip(*ax.get_legend_handles_labels())})
            fig.suptitle(f"{'Electricity' if kind == 'electricity' else 'District heating (urban central heat)'}"
                         f" in {label}: spare capacity, fuel cut {pct} % for {hours // 24} days "
                         f"({variant}, weather {year}, event {cell['start'] + shift:%d %b} – "
                         f"{cell['end'] - pd.Timedelta(hours=1) + shift:%d %b %Y})\n"
                         f"hourly, worst {DAYS} days of the event for all three fuels together: "
                         f"{windows[kind][0] + shift:%d %b} – {windows[kind][1] + shift:%d %b %Y}",
                         fontsize=10)
            fig.legend(list(handles.values()), list(handles), loc="outside lower center",
                       ncol=5, frameon=False, fontsize=9)
            png = d / f"fuel_spare_capacity_{label}_{kind}_{variant}_{pct}pct_{hours}h_{year}_zoom.png"
            fig.savefig(png, dpi=200, bbox_inches="tight")
            plt.close(fig)
            print(f"wrote {png}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("configs", nargs="*")
    parser.add_argument("--variant", help="Network variant (otherwise disruption.default_variant)")
    args = parser.parse_args()
    main(*args.configs, variant=args.variant)
