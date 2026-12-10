# SPDX-License-Identifier: MIT
"""Which unit sets DK2's electricity price? Price duration curves coloured by the
price-setter of each hour, separately for the AC (transmission) bus and the low-voltage bus.

Standalone (not part of the Snakemake workflow); run by scripts/run_duration_plots.sh
(step `setter`). Event dates come from the baseline analysis (event_windows.csv): one
window per weather year and duration, shared by every case of that duration.
Fuel campaigns use the same classification (step fuelsetter), with only the no-fuel-cut
baseline and the gas/oil/biomass -100 % cuts (4 panels; the 33/66 % cases are neither
loaded nor written to the CSVs), and whole-year focus pairs for each 100 % cut.
--variant 2025 --reference-year selects only 2025 and the reference weather year.

Figures (variant plotting.price_setter.variant, default disruption.default_variant):
  main   one figure per bus (AC, LV), weather year and duration in
         plotting.price_setter.duration_hours (default 720 and 2160 h = 30 and 90 days):
         a panel per case of that duration (7 cable combinations) plus the no-outage
         baseline -> 8 panels.
  focus  one figure per bus and weather year for plotting.price_setter.focus_hours
         (default 2160 h): only the no-outage baseline and plotting.price_setter.focus_case
         (default se_de_dk1 = all three cables out), over the WHOLE model year (every
         snapshot of the network), not only the event window.
  years  one figure per bus: the focus case at focus_hours, a panel per weather year
         (reference year first), each over its own event window.

Each panel: the hourly price of that bus over the event window (baseline: the same hours,
no outage; focus figure: the whole year), sorted from the highest to the lowest hour; every hour is a dot coloured by its
price-setter, on a linear axis. The bar under each panel shows the share of ALL those hours
per price-setter. Every disruption panel also has the no-outage price curve of the same
weather year and hours as a grey line, sorted on its own: the same x is the same rank, not
the same hour. Hours at a load-shedding price are left off the curve (counted in the
bar, and their number is written in the panel): a price at or above
disruption_plot_helpers.shedding_price_threshold, i.e. 1.1 x the short-run cost of the most
expensive power plant in the whole model (scales with the CO2 price: ~290 €/MWh in 2025,
~720 €/MWh in 2035). No plant can set such a price; it comes from load shedding, directly,
imported over a cable, or carried into a neighbouring hour by storage or flexible demand.

Price-setter = a unit running PARTIALLY in that hour (neither at its lower nor at its upper
limit): it delivers or takes the next MWh, so the price equals its marginal value. If
several are partial, the first in this order is named:
  1. Load shedding            DK2 sheds electricity
  2. Cable: <name>            the cable is used but not full: the price is set abroad
  3. Local plant              most expensive partial plant first: Oil, gas turbines,
                              Gas CHP, coal, biomass power, Biomass CHP, Waste CHP, ...
                              (a CHP's electricity price is fuel cost minus heat revenue)
  4. Wind/solar               wind or solar partial (below what the weather allows):
                              price = its variable cost, ~0-2 €/MWh
  5. Storage                  battery / V2G charging or discharging partially
  6. Demand side (no          no plant or cable is partial; district-heating heat pumps and
     producer at the margin)  resistive heaters, EV charging or electrolysis are partially on
                              and absorb the last MWh: they link the electricity
                              price to the heat price (x efficiency or COP) or to another
                              hour. Household heaters (rural / urban decentral) are left
                              out: they must deliver a fixed share of household heat every
                              hour and their tanks hold minutes, so they follow the price
                              instead of setting it. Only the units' own capacity limits are
                              checked, not e.g. EV driving demand.
  unclear                     none of the above. Kept in the CSVs but not drawn: no dot, no
                              legend entry; the bar leaves their share blank at its end and
                              the panel note gives their number.

Partial cable: with transmission losses PyPSA limits |flow| + loss (not p0) to the line's
capacity, so that sum is compared with the limit. A line with a directional exchange limit
(sector.directional_ac_limits, stored in n.meta; Øresund: 1,700 MW to SE, 1,300 MW to DK2)
is also full when its flow reaches that limit, which binds well before the thermal one.

Price check (CSV only, not drawn): each candidate's own marginal value is computed from the
model's prices and compared with its bus price (1 €/MWh or 1 %). A link between its limits
satisfies price0 + marginal cost = sum_i efficiency_i x price_i; a generator's value is
its marginal cost; an uncongested line's two prices differ only by the marginal loss
(tangent loss slopes). price_match = the named setter passes; strict_setter = the first
unit in the order above that is partial AND passes. Expected to agree with the label in
~100 % of hours (LP optimality); a gap points to a unit held by an extra constraint.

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
    price_setter_<label>_<AC|LV>_<variant>_all_years_<hours>h_<case>.png         years
    price_setter_<label>_hourly.csv     price, price-setter, shedding-price flag, price_match
                                        and strict_setter per hour, bus and case
    price_setter_<label>_summary.csv    hours, median price and % price match per price-setter
    price_setter_<label>_price_check.csv  per bus and case: % of hours whose label passes the
                                        price match, and % where it equals strict_setter
"""
import argparse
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
    BASE, CONFIGS, case_label, duration_label, event_cells, load_config, ordered_years,
    shedding_price_threshold,
)
from scripts.outage_helpers import (  # noqa: E402
    COLOR_OVERRIDES, INTERCONNECTOR_NAMES, POWER_RULES, build_colors,
)

DEFAULT_HOURS = [720, 2160]
DEFAULT_FOCUS_CASE, DEFAULT_FOCUS_HOURS = "se_de_dk1", 2160
SIDES = {"AC": "AC bus", "LV": "low-voltage bus"}
SHED, CURT, STORE, FLEX, UNCLEAR = ("Load shedding", "Wind/solar", "Storage",
                                    "Demand side (no producer at the margin)", "unclear")
PLANT_ORDER = ["Oil", "Gas turbines", "Gas CHP", "Coal", "Biomass power", "Biomass CHP",
               "Waste CHP", "Nuclear", "Hydrogen", "Other"]   # most expensive first
STORE_GROUPS = {"Battery", "EV discharging (V2G)"}
# household heat buses (scripts/household_heat_constraints.py): fixed share of demand each
# hour, own tank of minutes -> their heaters cannot respond to the electricity price
HOUSEHOLD_HEAT = {"rural heat", "urban decentral heat", "residential rural heat",
                  "residential urban decentral heat"}
FLEX_GROUPS = {"Heat pumps", "Resistive heaters", "EV charging"}
REFERENCE_COLOR = "#9a9a9a"   # the no-outage curve in the disruption panels
PRICE_TOL = 1.0   # €/MWh (or 1 % of the price, whichever is larger) for the price match
FIXED_COLORS = {SHED: "#dd2e23", CURT: "#9ecae1", STORE: "#7f7f7f", FLEX: "#000080",
                UNCLEAR: "#d9d9d9"}


def group(carrier):
    for pattern, g in POWER_RULES:
        if re.search(pattern, carrier):
            return g
    return "Other"


def line_flow(n, l, sn):
    """(flow, loss) of line l: PyPSA takes half the loss at each end, p0 = flow + loss/2,
    p1 = -flow + loss/2 (loss = 0 without transmission losses)."""
    p0, p1 = n.lines_t.p0.loc[sn, l], n.lines_t.p1.loc[sn, l]
    return (p0 - p1) / 2, (p0 + p1).clip(lower=0.0)


def loss_slopes(n, l, flow, loss):
    """(lo, hi) per hour: range of the marginal loss d(loss)/d|flow| at the current flow.
    Tangent losses (PyPSA-Eur's integer transmission_losses = number of tangents): the
    tight tangents give the slope (two at a kink). No losses: 0. Other modes: 0 to 1.99,
    which leaves only the sign of the price gap to check."""
    setting = (getattr(n, "meta", {}) or {}).get("solving", {}).get("options", {}).get(
        "transmission_losses", 0)
    zero = pd.Series(0.0, index=flow.index)
    if not setting:
        return zero, zero
    if isinstance(setting, dict) and setting.get("mode") == "tangents":
        setting = int(setting["segments"])
    if isinstance(setting, bool) or not isinstance(setting, int):
        return zero, zero + 1.99
    if "r_pu_eff" not in n.lines or not n.lines.r_pu_eff.any():
        n.calculate_dependent_values()
    r = n.lines.at[l, "r_pu_eff"]
    smax = n.get_switchable_as_dense("Line", "s_max_pu").loc[flow.index, l]
    s_nom = n.lines.at[l, "s_nom_max" if n.lines.at[l, "s_nom_extendable"] else "s_nom"]
    big, f = smax * s_nom, flow.abs()
    t = np.maximum(0.5, 1e-3 * loss)
    lines = [(zero, zero)]                                   # loss >= 0
    for k in range(1, setting + 1):
        p_k = k / setting * big
        lines.append((2 * r * p_k, -r * p_k ** 2))           # loss >= slope*|f| + offset
    lo, hi = zero + np.inf, zero - np.inf
    for slope, offset in lines:
        tight = (loss - (slope * f + offset)).abs() <= t
        lo, hi = lo.where(~tight, np.minimum(lo, slope)), hi.where(~tight, np.maximum(hi, slope))
    hi = hi.where(~((loss - r * big ** 2).abs() <= t), 1.99)    # loss at its upper bound
    none = ~np.isfinite(lo)
    return lo.where(~none, 0.0), hi.where(~none, 1.99).clip(upper=1.99)


def line_matches(p_ac, p_far, flow, ac_is_bus0, lo, hi):
    """Uncongested lossy line: price_recv (1 - l/2) = price_send (1 + l/2) for a marginal
    loss l in [lo, hi]. The gap is monotonic in l, so test both ends."""
    p0, p1 = (p_ac, p_far) if ac_is_bus0 else (p_far, p_ac)
    send, recv = p0.where(flow >= 0, p1), p1.where(flow >= 0, p0)
    gap = [(recv - send) - l / 2 * (recv + send) for l in (lo, hi)]
    t = np.maximum(PRICE_TOL, 0.01 * p_ac.abs())
    return (np.minimum(*gap) <= t) & (np.maximum(*gap) >= -t)


def price_setters(n, region, window):
    """-> {"AC": DataFrame(price, setter, price_match, strict_setter), "LV": ...} per hour
    in [window[0], window[1]).

    price_match: the named setter's own marginal value, computed from the model's prices,
    equals its bus price (within PRICE_TOL). strict_setter: the first unit in the priority
    order that is partial AND passes that price match (unclear if none)."""
    sn = n.snapshots[(n.snapshots >= window[0]) & (n.snapshots < window[1])]
    ac = region
    lv = f"{region} low voltage"
    elec = [ac, lv]
    L = n.links
    pmin = n.get_switchable_as_dense("Link", "p_min_pu").loc[sn]
    pmax = n.get_switchable_as_dense("Link", "p_max_pu").loc[sn]
    p0 = n.links_t.p0.loc[sn]
    price = n.buses_t.marginal_price.loc[sn]
    mc_link = n.get_switchable_as_dense("Link", "marginal_cost").loc[sn]
    mc_gen = n.get_switchable_as_dense("Generator", "marginal_cost").loc[sn]
    ports = [c[3:] for c in L.columns if re.fullmatch(r"bus[1-9]", c)]

    def tol(cap):
        return np.maximum(1.0, 0.002 * np.abs(cap))

    def partial(k):
        # strictly between the lower and upper limit; heat pumps run at negative p0
        lo, hi = L.at[k, "p_nom_opt"] * pmin[k], L.at[k, "p_nom_opt"] * pmax[k]
        t = tol(np.maximum(np.abs(lo), np.abs(hi)))
        return (p0[k] > lo + t) & (p0[k] < hi - t)

    def efficiency(k, port):
        attr = "efficiency" if port == "1" else f"efficiency{port}"
        if attr in n.links_t and k in n.links_t[attr].columns:
            return n.links_t[attr].loc[sn, k]          # e.g. heat pump COP per hour
        return pd.Series(float(L.at[k, attr]), index=sn)

    def link_value(k, bus):
        # a link between its limits satisfies  price0 + marginal cost = sum_i eff_i * price_i
        # (ports 1, 2, ...); solved for the price of the port at `bus`
        rest, own = pd.Series(0.0, index=sn), None
        for i in ports:
            b = L.at[k, f"bus{i}"]
            if not isinstance(b, str) or b not in price.columns:
                continue
            if b == bus and own is None:
                own = efficiency(k, i)
            else:
                rest += efficiency(k, i) * price[b]
        if L.at[k, "bus0"] == bus:
            return rest - mc_link[k]
        return (price[L.at[k, "bus0"]] + mc_link[k] - rest) / own

    def matches(bus, value):
        return (value - price[bus]).abs() <= np.maximum(PRICE_TOL, 0.01 * price[bus].abs())

    # AC and LV form one market while the distribution link is below its limit both ways
    coupled = pd.Series(True, index=sn)
    for k in L.index[(L.carrier == "electricity distribution grid") & L.bus0.isin(elec)
                     & L.bus1.isin(elec)]:
        cap = L.at[k, "p_nom_opt"] * pmax[k]
        coupled &= p0[k] < cap - tol(cap)

    # every candidate: (bus, partial mask, partial-and-price-match mask) per hour
    shed, cables, plants, curt, store, flex = [], [], {}, [], [], []

    G = n.generators[n.generators.bus.isin(elec)]
    is_shed = G.carrier.str.contains("shedding")
    p_gen = n.generators_t.p.reindex(columns=G.index, fill_value=0.0).loc[sn]
    for g in G.index[is_shed]:
        bus, m = G.at[g, "bus"], p_gen[g] > 0.1
        shed.append((bus, m, m & matches(bus, mc_gen[g])))
    R = G[~is_shed]
    if len(R):
        avail = n.get_switchable_as_dense("Generator", "p_max_pu").loc[sn, R.index] * R.p_nom_opt
        c = ((avail - p_gen[R.index]) > 1) & (p_gen[R.index] > 1)
        for bus in elec:
            gens = R.index[R.bus == bus]
            ok = c[gens] & pd.DataFrame({g: matches(bus, mc_gen[g]) for g in gens}, index=sn)
            curt.append((bus, c[gens].any(axis=1), ok.any(axis=1)))

    # directional exchange limits on Line-s (scripts/directional_ac_limits.py)
    directional = {rec["line"]: (rec["orientation"], float(rec["forward_mw"]),
                                 float(rec["reverse_mw"]))
                   for rec in ((n.meta or {}).get("directional_ac_limits") or {}).get("limits", [])}
    for (r, far), name in INTERCONNECTOR_NAMES.items():
        if r != region:
            continue
        part = pd.Series(False, index=sn)
        ok = pd.Series(False, index=sn)
        lines = n.lines.index[((n.lines.bus0 == ac) & (n.lines.bus1 == far))
                              | ((n.lines.bus1 == ac) & (n.lines.bus0 == far))]
        if len(lines):
            smax = n.get_switchable_as_dense("Line", "s_max_pu").loc[sn]
            for l in lines:
                cap = n.lines.at[l, "s_nom_opt"] * smax[l]
                flow, loss = line_flow(n, l, sn)
                # with losses PyPSA limits |flow| + loss (not p0) to the capacity
                m = (flow.abs() > 1) & (flow.abs() + loss < cap - tol(cap))
                if l in directional:          # e.g. Øresund 1,700 MW to SE / 1,300 MW to DK2
                    sign, forward, reverse = directional[l]
                    m &= ((sign * flow < forward - tol(forward))
                          & (sign * flow > -reverse + tol(reverse)))
                part |= m
                lo, hi = loss_slopes(n, l, flow, loss)
                ok |= m & line_matches(price[ac], price[far], flow,
                                       ac == n.lines.at[l, "bus0"], lo, hi)
        for k in L.index[(L.carrier == "DC") & (((L.bus0 == ac) & (L.bus1 == far))
                                                | ((L.bus1 == ac) & (L.bus0 == far)))]:
            m = partial(k) & (p0[k].abs() > 1)       # either direction if p_min_pu < 0
            part |= m
            ok |= m & matches(ac, link_value(k, ac))
        cables.append((f"Cable: {name}", ac, part, ok))

    touching = L.index[(L.bus0.isin(elec) | L.bus1.isin(elec)) & (L.p_nom_opt > 1)
                       & ~L.carrier.str.contains("DC|distribution")]
    for k in touching:
        g = group(L.at[k, "carrier"])
        bus = L.at[k, "bus1"] if L.at[k, "bus1"] in elec else L.at[k, "bus0"]
        far = L.at[k, "bus0"] if bus == L.at[k, "bus1"] else L.at[k, "bus1"]
        if n.buses.at[far, "carrier"] in HOUSEHOLD_HEAT:
            continue                   # household heaters follow fixed heat shares: price-takers
        m = partial(k)
        item = (bus, m, m & matches(bus, link_value(k, bus)))
        if g in STORE_GROUPS:
            store.append(item)
        elif g in FLEX_GROUPS or L.at[k, "bus0"] in elec:
            flex.append(item)          # takes electricity: heat pumps, chargers, electrolysis
        else:                          # delivers electricity: plants, CHPs, fuel cells
            plants.setdefault(g, []).append(item)

    out = {}
    for side, own in (("AC", ac), ("LV", lv)):
        def here(bus):
            return pd.Series(True, index=sn) if bus == own else coupled

        setter = pd.Series("", index=sn, dtype=object)
        strict = pd.Series("", index=sn, dtype=object)
        matched = pd.Series(False, index=sn)

        def assign(label, bus, m, ok):
            h = here(bus)
            setter[m & h & (setter == "")] = label
            matched[(setter == label) & ok & h] = True   # any unit of that label matches
            strict[ok & h & (strict == "")] = label

        for bus, m, ok in shed:
            assign(SHED, bus, m, ok)
        for label, bus, m, ok in cables:
            assign(label, bus, m, ok)
        for g in PLANT_ORDER + sorted(set(plants) - set(PLANT_ORDER)):
            for bus, m, ok in plants.get(g, []):
                assign(g, bus, m, ok)
        for label, items in ((CURT, curt), (STORE, store), (FLEX, flex)):
            for bus, m, ok in items:
                assign(label, bus, m, ok)
        setter[setter == ""] = UNCLEAR
        strict[strict == ""] = UNCLEAR
        out[side] = pd.DataFrame({"price": price[own], "setter": setter,
                                  "price_match": matched, "strict_setter": strict})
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


def plot_panels(cells, cases, labels, colors, title, ylabel, xlabel, ncols,
                bar_label="share of the event hours (%)", references=None, reference_label=""):
    """cells: {case: DataFrame(price, setter)}. A duration-curve panel per case, with a bar
    of the share of hours per price-setter underneath. references: {case: the no-outage
    DataFrame to draw in that panel as a grey curve}, named reference_label in the legend."""
    references = {c: d for c, d in (references or {}).items() if c in cells and len(d)}
    nrows = int(np.ceil(len(cases) / ncols))
    fig = plt.figure(figsize=(4.2 * ncols, 3.9 * nrows), constrained_layout=True)
    gs = fig.add_gridspec(2 * nrows, ncols, height_ratios=[1, 0.1] * nrows)
    # "unclear" hours are not drawn (no dot, no bar segment, no legend entry): the bar keeps
    # its share as a blank gap at the end and the panel note gives their number
    present = setter_order({s for d in cells.values() for s in d.setter.unique()} - {UNCLEAR})
    first = None
    for i, case in enumerate(cases):
        r, c = divmod(i, ncols)
        ax = fig.add_subplot(gs[2 * r, c], sharex=first, sharey=first)
        bar = fig.add_subplot(gs[2 * r + 1, c])
        first = first or ax
        ax.set_title(case_label(case, labels), fontsize=9)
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
            bar.set_xlabel(bar_label, fontsize=7.5)
        if case not in cells:
            ax.text(0.5, 0.5, "not solved", transform=ax.transAxes, ha="center",
                    va="center", color="#8a8a8a")
            continue
        d = cells[case].sort_values("price", ascending=False, kind="mergesort").reset_index(drop=True)
        # hours at load-shedding prices stay in the bar but not on the (linear) curve
        threshold = float(d["threshold"].iat[0]) if "threshold" in d and len(d) else np.inf
        hidden = d.price >= threshold
        if case in references:   # grey line behind the dots; shedding prices left off as well
            ref = references[case]
            curve = ref.price.sort_values(ascending=False).reset_index(drop=True)
            limit = float(ref["threshold"].iat[0]) if "threshold" in ref else np.inf
            ax.plot(curve.index, curve.where(curve < limit), color=REFERENCE_COLOR, lw=1.5,
                    zorder=2)
        for s in present:
            sub = d[(d.setter == s) & ~hidden]
            if not sub.empty:
                ax.scatter(sub.index, sub.price, s=4, lw=0, zorder=3,
                           color=colors.get(s, "#9e9e9e"))
        note = xlabel
        if hidden.any():
            note += (f"\n{int(hidden.sum())} h at load-shedding prices\n"
                     f"(≥ {threshold:,.0f} €/MWh) not shown")
        unclear = int((d.setter == UNCLEAR).sum())
        if unclear:
            note += f"\n{unclear} h without a clear price-setter not shown"
        ax.text(0.98, 0.95, note, transform=ax.transAxes, ha="right", va="top",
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
                         color="white" if s != CURT else "#333333")
            left += w
        bar.set_ylim(-0.5, 0.5)
    low = min([0.0] + [float(d.price.min()) for d in [*cells.values(), *references.values()]
                       if len(d)])
    first.set_ylim(bottom=low)
    fig.suptitle(title, fontsize=10)
    handles = [plt.Line2D([], [], marker="o", ls="", ms=6, color=colors.get(s, "#9e9e9e"),
                          label=s) for s in present]
    if references:
        handles.append(plt.Line2D([], [], color=REFERENCE_COLOR, lw=1.5,
                                  label=f"{reference_label} (price curve)"))
    fig.legend(handles=handles, loc="outside lower center", ncol=min(len(handles), 6),
               frameon=False, fontsize=8.5, title="price set by", title_fontsize=9)
    return fig


def save(fig, path):
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def main(*config_paths, variant=None, reference_year=False):
    cfg = load_config(config_paths or CONFIGS)["disruption"]
    plotting = cfg.get("plotting", {})
    opts = plotting.get("price_setter") or {}
    region, label = plotting.get("region", "DK0 0AC"), plotting.get("region_label", "DK2")
    labels = plotting.get("case_labels") or {}
    if cfg["campaign"] == "fuel":
        labels = {BASE: "no fuel cut", **labels}
    variant = str(variant or opts.get("variant") or cfg.get("default_variant", "2025"))
    if reference_year:
        year = cfg["default_weather_year"]
        cfg = {**cfg, "weather_years": {year: cfg["weather_years"][year]}}
    durations = [int(h) for h in (opts.get("duration_hours") or DEFAULT_HOURS)]
    focus_cases = opts.get("focus_cases") or ([opts["focus_case"]] if opts.get("focus_case") else
                  ["gas_100pct", "oil_100pct", "biomass_100pct"] if cfg["campaign"] == "fuel" else [DEFAULT_FOCUS_CASE])
    focus_hours = int(opts.get("focus_hours", DEFAULT_FOCUS_HOURS))
    fig_dir = Path(cfg["output_root"]) / cfg["campaign"] / "plots" / "price_setter"
    fig_dir.mkdir(parents=True, exist_ok=True)

    hourly, colors = [], dict(FIXED_COLORS)
    by_year = {side: {case: {} for case in focus_cases} for side in SIDES}
    base_by_year = {side: {} for side in SIDES}   # no outage, same event hours
    year_titles = {}
    for cell in event_cells(cfg):
        if cell["variant"] != variant or cell["hours"] not in durations:
            continue
        paths = cell["paths"]
        if cfg["campaign"] == "fuel":   # only no fuel cut and the -100 % cuts (4 panels)
            paths = {c: p for c, p in paths.items() if c == BASE or c.endswith("_100pct")}
        cases, cells = list(paths), {"AC": {}, "LV": {}}
        year_cells, year_span = {"AC": {}, "LV": {}}, {}   # focus figure: the whole year
        for case, path in paths.items():
            if not path.exists():
                print(f"not solved yet: {path}")
                continue
            print(f"loading {path}")
            n = pypsa.Network(path)
            bc = build_colors(n)
            colors.update({g: bc[g] for g in PLANT_ORDER if g in bc})
            colors.update({f"Cable: {name}": COLOR_OVERRIDES.get(name, "#5e3c99")
                           for name in INTERCONNECTOR_NAMES.values()})
            threshold, costliest = shedding_price_threshold(n)
            print(f"  load-shedding price threshold {threshold:,.0f} €/MWh "
                  f"(1.1 x costliest plant: {costliest})")
            for side, d in price_setters(n, region, (cell["start"], cell["end"])).items():
                d["threshold"] = threshold
                cells[side][case] = d
                hourly.append(d.assign(bus=side, variant=cell["variant"],
                                       weather_year=cell["year"],
                                       duration_hours=cell["hours"], case=case))
            if cell["hours"] == focus_hours and case in [BASE, *focus_cases]:
                year_span[case] = (n.snapshots[0], n.snapshots[-1])
                for side, d in price_setters(n, region, (n.snapshots[0], pd.Timestamp.max)).items():
                    d["threshold"] = threshold
                    year_cells[side][case] = d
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
            fig = plot_panels(cells[side], cases, labels, colors, title, ylabel, xlabel, ncols=4,
                              references={c: cells[side][BASE] for c in cases
                                          if c != BASE and BASE in cells[side]},
                              reference_label=case_label(BASE, labels))
            save(fig, fig_dir / (stem.format(side=side) + ".png"))
            for focus_case in focus_cases:
                if cell["hours"] != focus_hours or focus_case not in cases:
                    continue
                if year_cells[side]:
                    if len(set(year_span.values())) > 1:
                        print(f"  warning: the networks cover different periods: {year_span}")
                    first, last = next(iter(year_span.values()))
                    year_title = (f"Price-setter on the {label} {bus_name} – {cell['variant']}, "
                                  f"weather {cell['year']}: whole year {first:%d %b} – "
                                  f"{last:%d %b} (model calendar); disruption during the "
                                  f"{duration_label(cell['hours'])} event {cell['start']:%d %b} – "
                                  f"{cell['end']:%d %b}")
                    fig = plot_panels(year_cells[side], [BASE, focus_case], labels, colors,
                                      year_title, ylabel, "hours of the year,\nhighest price first",
                                      ncols=2, bar_label="share of the hours of the year (%)",
                                      references={focus_case: year_cells[side][BASE]}
                                      if BASE in year_cells[side] else None,
                                      reference_label=case_label(BASE, labels))
                    save(fig, fig_dir / (stem.format(side=side) + f"_{focus_case}.png"))
                if focus_case in cells[side]:
                    by_year[side][focus_case][cell["year"]] = cells[side][focus_case]
                    if BASE in cells[side]:
                        base_by_year[side][cell["year"]] = cells[side][BASE]
                    year_titles[cell["year"]] = (f"weather {cell['year']}\n"
                                                 f"{cell['start']:%d %b} – {cell['end']:%d %b}")

    # focus case across weather years: one panel per year (reference year first)
    years = [str(y) for y in ordered_years(cfg)]
    for focus_case in focus_cases:
        if not by_year["AC"][focus_case] or len(years) < 2:
            continue
        for side, bus_name in SIDES.items():
            title = (f"Price-setter on the {label} {bus_name} – {variant}, "
                     f"{case_label(focus_case, labels)}, {duration_label(focus_hours)}, "
                     "every weather year (model calendar)")
            fig = plot_panels(by_year[side][focus_case], years, year_titles, colors, title,
                              f"price {label} {side} (€/MWh)",
                              "event hours,\nhighest price first", ncols=len(years),
                              references=base_by_year[side],
                              reference_label=case_label(BASE, labels) + ", same weather year")
            save(fig, fig_dir / (f"price_setter_{label}_{side}_{variant}_all_years_"
                                 f"{focus_hours}h_{focus_case}.png"))

    if hourly:
        keys = ["bus", "variant", "weather_year", "duration_hours", "case"]
        h = pd.concat(hourly).rename_axis("model_snapshot").reset_index()
        h["shedding_price"] = h.price >= h.threshold
        h["same_as_strict"] = h.setter == h.strict_setter
        h[keys + ["model_snapshot", "price", "setter", "shedding_price", "price_match",
                  "strict_setter"]].to_csv(
            fig_dir / f"price_setter_{label}_hourly.csv", index=False, float_format="%.2f")
        s = (h.groupby(keys + ["setter"])
             .agg(hours=("price", "size"), median_price=("price", "median"),
                  price_match_pct=("price_match", "mean"))
             .reset_index())
        s["price_match_pct"] *= 100
        s.to_csv(fig_dir / f"price_setter_{label}_summary.csv", index=False, float_format="%.1f")
        print(s.to_string(index=False))
        # check: partial-only label vs. partial AND price match, per bus and case
        a = (h.groupby(keys)
             .agg(hours=("price", "size"), price_match_pct=("price_match", "mean"),
                  same_as_strict_pct=("same_as_strict", "mean"))
             .reset_index())
        a[["price_match_pct", "same_as_strict_pct"]] *= 100
        a.to_csv(fig_dir / f"price_setter_{label}_price_check.csv", index=False,
                 float_format="%.1f")
        print("\nprice check (% of event hours):")
        print(a.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("configs", nargs="*")
    parser.add_argument("--variant")
    parser.add_argument("--reference-year", action="store_true", help="Only the configured reference weather year")
    args = parser.parse_args()
    main(*args.configs, variant=args.variant, reference_year=args.reference_year)
