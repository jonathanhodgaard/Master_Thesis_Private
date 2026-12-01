# SPDX-License-Identifier: MIT
"""Which unit sets DK2's electricity price? Price duration curves coloured by the
price-setter of each hour, separately for the AC (transmission) bus and the low-voltage bus.

Standalone (not part of the Snakemake workflow); run by scripts/run_duration_plots.sh
(step `setter`). Event dates come from the baseline analysis (event_windows.csv): one
window per weather year and duration, shared by every case of that duration.

Figures (variant plotting.price_setter.variant, default disruption.default_variant):
  main   one figure per bus (AC, LV), weather year and duration in
         plotting.price_setter.duration_hours (default 720 and 2160 h = 30 and 90 days):
         a panel per case of that duration (7 cable combinations) plus the no-outage
         baseline -> 8 panels.
  focus  one figure per bus and weather year for plotting.price_setter.focus_hours
         (default 2160 h): only the no-outage baseline and plotting.price_setter.focus_case
         (default se_de_dk1 = all three cables out).

Each panel: the hourly price of that bus over the event window (baseline: the same hours,
no outage), sorted from the highest to the lowest hour; every hour is a dot coloured by its
price-setter. The bar under each panel shows the share of those hours per price-setter.

Price-setter = a unit running PARTIALLY in that hour (neither at its lower nor at its upper
limit): it delivers or takes the next MWh, so the price equals its marginal value. If
several are partial, the first in this order is named:
  1. Load shedding            DK2 sheds electricity
  2. Cable: <name>            the cable is used but not full: the price is set abroad
  3. Local plant              most expensive partial plant first: Oil, gas turbines,
                              Gas CHP, coal, biomass power, Biomass CHP, Waste CHP, ...
                              (a CHP's electricity price is fuel cost minus heat revenue)
  4. Curtailment (wind/solar) wind or solar curtailed: price ~0
  5. Storage                  battery / V2G charging or discharging partially
  6. Flexible demand,         heat pumps, resistive heaters, EV charging, electrolysis
     uncertain                partially on (their alternative sets what they pay).
                              Uncertain: only the unit's own capacity limits are checked,
                              not other constraints that may pin it (household heat
                              shares, EV driving demand), so it may not be free to adjust.
  unclear                     none of the above

AC and low voltage (LV): the two buses are joined by the distribution grid link (3 %
losses). While that link is not at its limit in either direction they act as one market
(prices differ only by the losses), so a unit on either bus can set the price of both.
When the link is full, the prices split: only units on the bus itself count. LV units are
household loads, rooftop solar, EV charging / V2G, home batteries, household heat pumps
and the electricity load shedding; cables and large plants sit on the AC bus.

Reads {output_root}/base_cases/{variant}/{weather_year}/event_windows.csv and every
network_solved.nc that exists. Run from the repository root, config files merged in order::

    python scripts/plot_price_setter.py config/config.disruption_common.yaml config/config.interconnector_disruption.yaml

Output: {output_root}/{campaign}/plots/price_setter/
    price_setter_<label>_<AC|LV>_<variant>_<weather year>_<hours>h.png          main
    price_setter_<label>_<AC|LV>_<variant>_<weather year>_<hours>h_<case>.png   focus
    price_setter_<label>_hourly.csv     price and price-setter per hour, bus and case
    price_setter_<label>_summary.csv    hours and median price per price-setter
"""
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pypsa

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.disruption_plot_helpers import (  # noqa: E402
    BASE, CONFIGS, case_label, duration_label, event_cells, load_config,
)
from scripts.outage_helpers import (  # noqa: E402
    COLOR_OVERRIDES, INTERCONNECTOR_NAMES, POWER_RULES, build_colors,
)

DEFAULT_HOURS = [720, 2160]
DEFAULT_FOCUS_CASE, DEFAULT_FOCUS_HOURS = "se_de_dk1", 2160
SIDES = {"AC": "AC bus", "LV": "low-voltage bus"}
LINTHRESH = 10.0                        # EUR/MWh: linear below, logarithmic above
SHED, CURT, STORE, FLEX, UNCLEAR = ("Load shedding", "Curtailment (wind/solar)", "Storage",
                                    "Flexible demand, uncertain", "unclear")
PLANT_ORDER = ["Oil", "Gas turbines", "Gas CHP", "Coal", "Biomass power", "Biomass CHP",
               "Waste CHP", "Nuclear", "Hydrogen", "Other"]   # most expensive first
STORE_GROUPS = {"Battery", "EV discharging (V2G)"}
FLEX_GROUPS = {"Power-to-heat", "EV charging"}
FIXED_COLORS = {SHED: "#dd2e23", CURT: "#9ecae1", STORE: "#7f7f7f", FLEX: "#000080",
                UNCLEAR: "#d9d9d9"}


def group(carrier):
    for pattern, g in POWER_RULES:
        if re.search(pattern, carrier):
            return g
    return "Other"


def price_setters(n, region, window):
    """-> {"AC": DataFrame(price, setter), "LV": ...} per hour in [window[0], window[1])."""
    sn = n.snapshots[(n.snapshots >= window[0]) & (n.snapshots < window[1])]
    ac = region
    lv = f"{region} low voltage"
    elec = [ac, lv]
    L = n.links
    pmin = n.get_switchable_as_dense("Link", "p_min_pu").loc[sn]
    pmax = n.get_switchable_as_dense("Link", "p_max_pu").loc[sn]
    p0 = n.links_t.p0.loc[sn]

    def tol(cap):
        return np.maximum(1.0, 0.002 * np.abs(cap))

    def partial(k):
        # strictly between the lower and upper limit; heat pumps run at negative p0
        lo, hi = L.at[k, "p_nom_opt"] * pmin[k], L.at[k, "p_nom_opt"] * pmax[k]
        t = tol(np.maximum(np.abs(lo), np.abs(hi)))
        return (p0[k] > lo + t) & (p0[k] < hi - t)

    # AC and LV form one market while the distribution link is below its limit both ways
    coupled = pd.Series(True, index=sn)
    for k in L.index[(L.carrier == "electricity distribution grid") & L.bus0.isin(elec)
                     & L.bus1.isin(elec)]:
        cap = L.at[k, "p_nom_opt"] * pmax[k]
        coupled &= p0[k] < cap - tol(cap)

    # every candidate: (label, bus, hourly partial mask), in priority order per category
    shed, cables, plants, curt, store, flex = [], [], {}, [], [], []

    G = n.generators[n.generators.bus.isin(elec)]
    is_shed = G.carrier.str.contains("shedding")
    p_gen = n.generators_t.p.reindex(columns=G.index, fill_value=0.0).loc[sn]
    for g in G.index[is_shed]:
        shed.append((G.at[g, "bus"], p_gen[g] > 0.1))
    R = G[~is_shed]
    if len(R):
        avail = n.get_switchable_as_dense("Generator", "p_max_pu").loc[sn, R.index] * R.p_nom_opt
        c = ((avail - p_gen[R.index]) > 1) & (p_gen[R.index] > 1)
        for bus in elec:
            curt.append((bus, c.loc[:, R.bus == bus].any(axis=1)))

    for (r, far), name in INTERCONNECTOR_NAMES.items():
        if r != region:
            continue
        part = pd.Series(False, index=sn)
        lines = n.lines.index[((n.lines.bus0 == ac) & (n.lines.bus1 == far))
                              | ((n.lines.bus1 == ac) & (n.lines.bus0 == far))]
        if len(lines):
            smax = n.get_switchable_as_dense("Line", "s_max_pu").loc[sn]
            for l in lines:
                cap = n.lines.at[l, "s_nom_opt"] * smax[l]
                f = n.lines_t.p0.loc[sn, l].abs()
                part |= (f > 1) & (f < cap - tol(cap))
        for k in L.index[(L.carrier == "DC") & (((L.bus0 == ac) & (L.bus1 == far))
                                                | ((L.bus1 == ac) & (L.bus0 == far)))]:
            cap = L.at[k, "p_nom_opt"] * pmax[k]
            part |= (p0[k] > 1) & (p0[k] < cap - tol(cap))
        cables.append((f"Cable: {name}", ac, part))

    touching = L.index[(L.bus0.isin(elec) | L.bus1.isin(elec)) & (L.p_nom_opt > 1)
                       & ~L.carrier.str.contains("DC|distribution")]
    for k in touching:
        g = group(L.at[k, "carrier"])
        bus = L.at[k, "bus1"] if L.at[k, "bus1"] in elec else L.at[k, "bus0"]
        m = partial(k)
        if g in STORE_GROUPS:
            store.append((bus, m))
        elif g in FLEX_GROUPS or L.at[k, "bus0"] in elec:
            flex.append((bus, m))      # takes electricity: heat pumps, chargers, electrolysis
        else:                          # delivers electricity: plants, CHPs, fuel cells
            plants.setdefault(g, []).append((bus, m))

    price = n.buses_t.marginal_price.loc[sn]
    out = {}
    for side, own in (("AC", ac), ("LV", lv)):
        def here(bus):
            return pd.Series(True, index=sn) if bus == own else coupled

        setter = pd.Series("", index=sn, dtype=object)

        def assign(mask, label):
            m = mask & (setter == "")
            setter[m] = label

        for bus, m in shed:
            assign(m & here(bus), SHED)
        for label, bus, m in cables:
            assign(m & here(bus), label)
        for g in PLANT_ORDER + sorted(set(plants) - set(PLANT_ORDER)):
            for bus, m in plants.get(g, []):
                assign(m & here(bus), g)
        for label, items in ((CURT, curt), (STORE, store), (FLEX, flex)):
            for bus, m in items:
                assign(m & here(bus), label)
        setter[setter == ""] = UNCLEAR
        out[side] = pd.DataFrame({"price": price[own], "setter": setter})
    return out


def setter_order(names):
    def rank(s):
        if s == SHED:
            return (0, 0, s)
        if s.startswith("Cable"):
            return (1, 0, s)
        if s in PLANT_ORDER:
            return (2, PLANT_ORDER.index(s), s)
        tail = [CURT, STORE, FLEX, UNCLEAR]
        return (3, tail.index(s) if s in tail else 9, s)
    return sorted(names, key=rank)


def plot_panels(cells, cases, labels, colors, title, ylabel, xlabel, ncols):
    """cells: {case: DataFrame(price, setter)}. A duration-curve panel per case, with a bar
    of the share of hours per price-setter underneath."""
    nrows = int(np.ceil(len(cases) / ncols))
    fig = plt.figure(figsize=(4.2 * ncols, 3.9 * nrows), constrained_layout=True)
    gs = fig.add_gridspec(2 * nrows, ncols, height_ratios=[1, 0.1] * nrows)
    present = setter_order({s for d in cells.values() for s in d.setter.unique()})
    first = None
    for i, case in enumerate(cases):
        r, c = divmod(i, ncols)
        ax = fig.add_subplot(gs[2 * r, c], sharex=first, sharey=first)
        bar = fig.add_subplot(gs[2 * r + 1, c])
        first = first or ax
        ax.set_title(case_label(case, labels), fontsize=9)
        ax.set_yscale("symlog", linthresh=LINTHRESH, linscale=0.4)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:,.0f}"))
        ax.grid(color="#e0e0e0", lw=0.5)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if c == 0:
            ax.set_ylabel(ylabel, fontsize=8.5)
            bar.set_ylabel("hours", fontsize=7.5, rotation=0, ha="right", va="center")
        bar.set_xlim(0, 100)
        bar.set_yticks([])
        bar.set_xticks([0, 25, 50, 75, 100])
        bar.tick_params(labelsize=7)
        for sp in ("top", "right", "left"):
            bar.spines[sp].set_visible(False)
        if r == nrows - 1 or i + ncols >= len(cases):
            bar.set_xlabel("share of the event hours (%)", fontsize=7.5)
        if case not in cells:
            ax.text(0.5, 0.5, "not solved", transform=ax.transAxes, ha="center",
                    va="center", color="#8a8a8a")
            continue
        d = cells[case].sort_values("price", ascending=False, kind="mergesort").reset_index(drop=True)
        for s in present:
            sub = d[d.setter == s]
            if not sub.empty:
                ax.scatter(sub.index, sub.price, s=4, lw=0, zorder=3,
                           color=colors.get(s, "#9e9e9e"))
        ax.text(0.98, 0.95, xlabel, transform=ax.transAxes, ha="right", va="top",
                fontsize=6.5, color="#6b6b6b")
        counts = d.setter.value_counts()
        share = counts / counts.sum() * 100 if counts.sum() else counts
        left = 0.0
        for s in present:
            w = share.get(s, 0.0)
            if w <= 0:
                continue
            bar.barh(0, w, left=left, height=1.0, color=colors.get(s, "#9e9e9e"),
                     edgecolor="white", lw=0.4)
            if w >= 8:
                bar.text(left + w / 2, 0, f"{w:.0f}", ha="center", va="center", fontsize=6.5,
                         color="white" if s not in (CURT, UNCLEAR) else "#333333")
            left += w
        bar.set_ylim(-0.5, 0.5)
    first.set_ylim(bottom=0)
    fig.suptitle(title, fontsize=10)
    handles = [plt.Line2D([], [], marker="o", ls="", ms=6, color=colors.get(s, "#9e9e9e"),
                          label=s) for s in present]
    fig.legend(handles=handles, loc="outside lower center", ncol=min(len(handles), 6),
               frameon=False, fontsize=8.5, title="price set by", title_fontsize=9)
    return fig


def save(fig, path):
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def main(*config_paths):
    cfg = load_config(config_paths or CONFIGS)["disruption"]
    plotting = cfg.get("plotting", {})
    opts = plotting.get("price_setter") or {}
    region, label = plotting.get("region", "DK0 0AC"), plotting.get("region_label", "DK2")
    labels = plotting.get("case_labels") or {}
    variant = str(opts.get("variant") or cfg.get("default_variant", "2025"))
    durations = [int(h) for h in (opts.get("duration_hours") or DEFAULT_HOURS)]
    focus_case = opts.get("focus_case", DEFAULT_FOCUS_CASE)
    focus_hours = int(opts.get("focus_hours", DEFAULT_FOCUS_HOURS))
    fig_dir = Path(cfg["output_root"]) / cfg["campaign"] / "plots" / "price_setter"
    fig_dir.mkdir(parents=True, exist_ok=True)

    hourly, colors = [], dict(FIXED_COLORS)
    for cell in event_cells(cfg):
        if cell["variant"] != variant or cell["hours"] not in durations:
            continue
        cases, cells = list(cell["paths"]), {"AC": {}, "LV": {}}
        for case, path in cell["paths"].items():
            if not path.exists():
                print(f"not solved yet: {path}")
                continue
            print(f"loading {path}")
            n = pypsa.Network(path)
            bc = build_colors(n)
            colors.update({g: bc[g] for g in PLANT_ORDER if g in bc})
            colors.update({f"Cable: {name}": COLOR_OVERRIDES.get(name, "#5e3c99")
                           for name in INTERCONNECTOR_NAMES.values()})
            for side, d in price_setters(n, region, (cell["start"], cell["end"])).items():
                cells[side][case] = d
                hourly.append(d.assign(bus=side, variant=cell["variant"],
                                       weather_year=cell["year"],
                                       duration_hours=cell["hours"], case=case))
            del n
        if not cells["AC"]:
            continue

        stem = f"price_setter_{label}_{{side}}_{cell['variant']}_{cell['year']}_{cell['hours']}h"
        period = (f"{duration_label(cell['hours'])} event {cell['start']:%d %b %H:%M} – "
                  f"{cell['end']:%d %b %H:%M} (model calendar)")
        xlabel = "event hours,\nhighest price first"
        for side, bus_name in SIDES.items():
            ylabel = f"price {label} {side} (€/MWh)"
            title = f"Price-setter on the {label} {bus_name} – {cell['variant']}, weather {cell['year']}: {period}"
            fig = plot_panels(cells[side], cases, labels, colors, title, ylabel, xlabel, ncols=4)
            save(fig, fig_dir / (stem.format(side=side) + ".png"))
            if cell["hours"] == focus_hours and focus_case in cases:
                fig = plot_panels(cells[side], [BASE, focus_case], labels, colors, title,
                                  ylabel, xlabel, ncols=2)
                save(fig, fig_dir / (stem.format(side=side) + f"_{focus_case}.png"))

    if hourly:
        keys = ["bus", "variant", "weather_year", "duration_hours", "case"]
        h = pd.concat(hourly).rename_axis("model_snapshot").reset_index()
        h[keys + ["model_snapshot", "price", "setter"]].to_csv(
            fig_dir / f"price_setter_{label}_hourly.csv", index=False, float_format="%.2f")
        s = (h.groupby(keys + ["setter"])
             .agg(hours=("price", "size"), median_price=("price", "median"))
             .reset_index())
        s.to_csv(fig_dir / f"price_setter_{label}_summary.csv", index=False, float_format="%.1f")
        print(s.to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
