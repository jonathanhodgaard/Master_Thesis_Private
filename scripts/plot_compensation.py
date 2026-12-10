# SPDX-License-Identifier: MIT
"""What covers the lost import, and which heat sources take over, per outage duration.

Compensation and heat-shift plots of plot_disruption_spread.py (archived), now summed over
each duration's event window instead of a fixed 1 Dec - 1 Mar. Standalone (not part of the
Snakemake workflow), interconnector campaign, network variant disruption.default_variant
(2025), overridable with --variant. The duration-plot runner invokes every configured
variant. One figure of each kind per weather year and outage duration, one column per
interconnector case (SE, DE, DK1, pairs, all), all compared with the same weather year's
no-outage run over the SAME event hours:

  compensation  100 % = the net import the case loses on the cut cables (case minus
                no-outage run, over the event window), split into what covers it (above 0:
                other cables, local plants turned up, own use turned down, storage, load
                shedding) and what makes it larger (below 0). Columns only when the lost
                import is at least 100 GWh x (event hours / 2160), i.e. 100 GWh for the
                90-day outages, proportionally less for shorter ones.
  heat_shift    change in heat production per source in DK2 (GWh, case minus no-outage
                run, over the event window): which heat sources replace the electric
                heating that is turned down. Heat demand is fixed, so up = down.
  power_shift   electricity output, GROSS imports and exports per cable, net storage
                discharge and own-use changes in GWh. Positive = increased flow/use;
                negative = decreased. Own use and exports are hatched: a negative heat
                pump change frees electricity, a negative export keeps it in DK2.
                A cut cable DK2 exported on shows as "Export: <cable>" turned down (net
                flows would show it as more import). Each column notes the net import of
                its cut cables, no outage -> case. Includes the cut cables and cases with
                no lost import; no % threshold.

DK2 = plotting.region (default DK0 0AC). Window energies are cached in the CSV below; a
network is only reloaded when it is new or its file changed. Run from the repository root,
config files merged in order (common file first)::

    python scripts/plot_compensation.py config/config.disruption_common.yaml config/config.interconnector_disruption.yaml

Output: {output_root}/interconnector/plots/compensation/
    compensation_<label>_<variant>_<year>_<hours>h.png
    heat_shift_<label>_<variant>_<year>_<hours>h.png
    power_shift_<label>_<variant>_<year>_<hours>h.png / .svg
    compensation_<label>_<variant>.csv, heat_shift_<label>_<variant>.csv   plotted values
    window_energy_<label>_<variant>.csv                                     cache
    power_shift_<label>_<variant>.csv      exact electricity changes, including small ones;
                                           also "Net import: <cable>" rows (in_figure False)
                                           and a cut flag per row
"""
import argparse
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
)
from scripts.outage_helpers import (  # noqa: E402
    ELECTRIC_HEAT, INTERCONNECTOR_NAMES, NON_SOURCE_GROUPS, SUPPLY_ORDER, USE_ORDER, build_colors,
    interconnector_groups, region_balance,
)


def case_ticks(cases, labels):
    return [case_label(c, labels).replace(" + ", " +\n") for c in cases]


GROUP_GAP = 0.6


SHED = "Load shedding"


COMP_MIN_GWH = 100.0   # columns only for cases that lose at least this net import


OTHER = "Other (each < 1 %)"


ARROW = {"up": "↑", "down": "↓", "": ""}


HEAT_ELECTRIC = ELECTRIC_HEAT   # electricity -> heat


def is_own_use(group):
    """On the POWER buses: a group that only uses electricity (hatched in the figures)."""
    return group in ELECTRIC_HEAT or (group in USE_ORDER and group not in SUPPLY_ORDER)


HEAT_DEMAND = "Heat demand"


HEAT_ORDER = ["Biomass CHP", "Gas CHP", "Waste CHP", "Coal", "Oil", "Biomass boilers",
              "Gas boilers", "Oil boilers", "Heat pumps", "Resistive heaters",
              "Thermal storage", "Other", HEAT_DEMAND, SHED]


OTHER_HEAT = "Small changes (merged)"


def x_positions(cases):
    # groups by number of outages: base (0), singles (1), pairs (2), all (3)
    def group(case):
        if case.startswith("base"):
            return 0
        if case == "eastern_denmark_all":
            return 3
        return 1 + case.replace("_interconnector", "").count("_")
    pos, x, last = {}, 0.0, None
    for c in cases:
        g = group(c)
        if last is not None and g != last:
            x += GROUP_GAP
        pos[c], x, last = x, x + 1, g
    return pos


def _text_color(hex_color):
    r, g, b = (int(hex_color.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4))
    return "black" if 0.299 * r + 0.587 * g + 0.114 * b > 0.55 else "white"


def window_energy(bal, window, colors):
    """Energy (GWh) over the window, long DataFrame (kind, group, GWh, color):
    supply = positive hours of each local group (incl. load shedding), use = negative hours
    of each local group (as a positive number), link = net flow per interconnector
    (+ = into the region), import / export = gross flow per interconnector in / out of
    the region (hours flowing in, hours flowing out, both positive numbers),
    storage = net discharge of storage and V2G together."""
    bal = bal.loc[window[0]:window[1]]
    bal = bal[bal.index < pd.Timestamp(window[1])]  # end is exclusive
    ics = interconnector_groups(bal)
    local = bal.drop(columns=ics + NON_SOURCE_GROUPS, errors="ignore")
    parts = [("supply", local.clip(lower=0).sum()), ("use", -local.clip(upper=0).sum()),
             ("link", bal[ics].sum()),
             ("import", bal[ics].clip(lower=0).sum()), ("export", -bal[ics].clip(upper=0).sum()),
             ("storage", pd.Series({"Storage": bal.reindex(columns=NON_SOURCE_GROUPS)
                                    .fillna(0.0).sum(axis=1).sum()}))]
    rows = [(kind, g, v / 1e3, colors.get(g, "")) for kind, s in parts for g, v in s.items()]
    return pd.DataFrame(rows, columns=["kind", "group", "GWh", "color"])


def cut_groups(n, region, outages):
    # interconnector groups (as named in region_balance) of the lines/links a case cuts
    groups = set()
    for o in outages or []:
        for comp, names in (("Line", o.get("lines") or []), ("Link", o.get("links") or [])):
            st = n.components[comp].static
            for name in map(str, names):
                if name not in st.index:
                    continue
                far = st.at[name, "bus1"] if st.at[name, "bus0"] == region else st.at[name, "bus0"]
                groups.add(INTERCONNECTOR_NAMES.get((region, far), f"Interconnectors {far[:2]}"))
    return sorted(groups)


def compensation(energy, year, case, base_case):
    """What covers the net import a case loses, vs the same-year base case, over the
    window (GWh, case minus base).

    lost import = drop of the net import (+ in, - out, over the window) on the links the
    case cuts (kind="cut" rows); <= 0 if DK2 exported on them (a lost export). Net flows:
    transit through the region does not count as import. The balance gives
        lost import = sum of the contributions
    contribution (+ = covers the lost import, - = makes it larger):
      Import: <link>   change of the net import on a link still in service
      <group>          change of local production minus change of local use of the group
                       (a group that is both, e.g. Hydrogen, is netted)
      Storage          change of the net discharge (storage and V2G)
      Load shedding    change of load shedding
    direction: what really happened to the technology, "up" or "down" (a use group that
    is turned down covers the lost import, so it has contribution + and direction down).
    Returns dict(lost, comp=Series GWh, direction={name: "up"/"down"},
    style={name: (color, use group)}), or None if the base case is not solved.
    """
    def cell(c):
        e = energy[(energy.weather_year == year) & (energy.case == c)]
        colors = e[e.kind != "cut"].drop_duplicates("group").set_index("group").color
        return e.set_index(["kind", "group"]).GWh, colors

    if not ((energy.weather_year == year) & (energy.case == base_case)).any():
        return None
    (c, colors), (b, _) = cell(case), cell(base_case)
    d = c.sub(b, fill_value=0.0)
    kinds = set(d.index.get_level_values(0))
    link = d.xs("link") if "link" in kinds else pd.Series(dtype=float)
    cut = list(c.xs("cut").index) if "cut" in c.index.get_level_values(0) else []
    lost = float(-link.reindex(cut).fillna(0.0).sum())
    supply = d.xs("supply") if "supply" in kinds else pd.Series(dtype=float)
    use = d.xs("use") if "use" in kinds else pd.Series(dtype=float)

    def color(g, default="#9e9e9e"):
        v = colors.get(g)
        return v if isinstance(v, str) and v else default

    comp, direction, style = {}, {}, {}
    for g, v in link.drop(cut, errors="ignore").items():  # links still in service
        comp[f"Import: {g}"] = v
        direction[f"Import: {g}"] = "up" if v >= 0 else "down"
        style[f"Import: {g}"] = (color(g), False)
    for g in supply.index.union(use.index):
        ds, du = float(supply.get(g, 0.0)), float(use.get(g, 0.0))
        comp[g] = ds - du
        use_group = is_own_use(g)
        # direction of the group's main flow: its use for a use group, else the larger
        # of the production and use change
        main = du if use_group or abs(du) > abs(ds) else ds
        direction[g] = "up" if main >= 0 else "down"
        style[g] = ("#dd2e23", False) if g == SHED else (color(g, "#a6a6a6"), use_group)
    if "storage" in kinds:
        v = float(d.xs("storage").sum())
        comp["Storage"] = v
        direction["Storage"] = "up" if v >= 0 else "down"
        style["Storage"] = ("#7f7f7f", False)
    comp = pd.Series(comp, dtype=float)
    residual = lost - comp.sum()
    if abs(residual) > max(0.005 * abs(lost), 0.5):
        comp["Balance residual"] = residual
        direction["Balance residual"] = ""
        style["Balance residual"] = ("#ffffff", False)
    return {"lost": lost, "comp": comp, "direction": direction, "style": style}


def comp_order(names, own_use=()):
    # from 0 outwards: other links, production groups (supply order), storage,
    # use groups (use order), other, load shedding last. own_use: names to rank as uses
    # (heat pumps and resistive heaters are sources in a heat figure, uses in a power one)
    def rank(name):
        if name.startswith("Import: "):
            return (0, 0, name)
        if name == SHED:
            return (6, 0, name)
        if name in SUPPLY_ORDER and name not in own_use:
            return (1, SUPPLY_ORDER.index(name), name)
        if name == "Storage":
            return (2, 0, name)
        if name in USE_ORDER:
            return (3, USE_ORDER.index(name), name)
        if name.startswith("Other"):
            return (5, 0, name)
        return (4, 0, name)
    return sorted(names, key=rank)


def comp_plot(results, cases, labels, solved, span, min_gwh=COMP_MIN_GWH, min_share=1.0,
              min_inside=4.0):
    """One column per outage case that loses at least min_gwh of net import over the
    event window `span` (label text):
    100 % = that lost import, split into what covers it (above 0) and what makes it
    larger (below 0). The arrow in a block is what really happened to the technology
    (turned up / down): e.g. Heat pumps with a down arrow above 0 = heat pumps
    turned down, which frees electricity. Contributions below min_share % in every column
    are merged; load shedding is always kept. Cases with a small or no lost import
    (DK2 exported on the cut cables) get a note instead of a column."""
    res = {c: r for c, r in results.items() if r and r["lost"] >= min_gwh}
    digits = 0 if min_gwh >= 10 else 1 if min_gwh >= 1 else 2   # GWh text for short events
    shares = {c: r["comp"] / r["lost"] * 100 for c, r in res.items()}
    keep = {n for s in shares.values() for n, v in s.items()
            if abs(v) >= min_share or (n == SHED and v > 0)}
    style = {n: st for r in res.values() for n, st in r["style"].items()}
    style[OTHER] = ("#e0e0e0", False)
    merged = {}
    for c, s in shares.items():
        small = s[~s.index.isin(keep)]
        merged[c] = pd.concat([s[s.index.isin(keep)],
                               pd.Series({OTHER: small.sum()})
                               if len(small) and abs(small.sum()) >= 0.05
                               else pd.Series(dtype=float)])
    order = comp_order({n for s in merged.values() for n in s.index},
                       {n for n, st in style.items() if st[1]})

    pos = x_positions(cases)
    fig, ax = plt.subplots(figsize=(12.5, 6.2), constrained_layout=True)
    tops, bottoms, notes = [100.0], [0.0], []
    for case in cases:
        x = pos[case]
        r = results.get(case)
        if case not in solved or not r:
            notes.append((x, "not solved"))
            continue
        if case not in merged:
            lost = r["lost"]
            notes.append((x, f"small loss\n({lost:,.{digits}f} GWh)" if lost > 0 else
                          f"no import lost\n(lost export {-lost:,.{digits}f} GWh)"))
            continue
        s, direction = merged[case], r["direction"]
        up, down = 0.0, 0.0
        for g in order:
            v = float(s.get(g, 0.0))
            if v == 0:
                continue
            col, use_group = style[g]
            bottom = up if v > 0 else down + v
            ax.bar(x, abs(v), bottom=bottom, width=0.7, color=col, lw=0.8,
                   edgecolor="#7f0000" if g == SHED else "white",
                   hatch="////" if g == SHED else ("xx" if use_group else None), label=g)
            if abs(v) >= min_inside:
                ax.text(x, bottom + abs(v) / 2, f"{ARROW[direction.get(g, '')]} {v:.0f} %",
                        ha="center", va="center", fontsize=8,
                        color=_text_color(col if col.startswith("#") else "#9e9e9e"))
            if v > 0:
                up += v
            else:
                down += v
        shed = float(r["comp"].get(SHED, 0.0))
        note = f"lost import\n{r['lost']:,.{digits}f} GWh"
        if shed > 0:
            note += f"\nshed {shed:,.{digits + 1}f} GWh"
        ax.text(x, max(up, 100) + 2, note, ha="center", va="bottom", fontsize=7.5)
        tops.append(max(up, 100))
        bottoms.append(down)

    ax.set_ylim(min(min(bottoms) * 1.15, -2), max(tops) + 25)
    for x, text in notes:
        ax.text(x, 50, text, ha="center", va="center", rotation=90, fontsize=8.5,
                color="#8a8a8a")
    xs = sorted(pos.values())
    for a, b in zip(xs, xs[1:]):
        if b - a > 1:
            ax.axvline((a + b) / 2, color="#9e9e9e", lw=0.8, ls=":")
    ax.axhline(0, color="#1a1a1a", lw=0.8)
    ax.set_xticks([pos[c] for c in cases], case_ticks(cases, labels), fontsize=8.5)
    ax.set_xlim(min(xs) - 0.6, max(xs) + 0.6)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f} %"))
    ax.set_ylabel("share of the lost net import\n"
                  f"(vs same-year no-outage case, {span})")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    handles = {lab: h for h, lab in zip(*ax.get_legend_handles_labels())}
    shown = [g for g in reversed(order) if g in handles]
    ax.legend([handles[g] for g in shown], shown, loc="upper left", bbox_to_anchor=(1.01, 1.0),
              frameon=False, fontsize=8.5, title_fontsize=8,
              title="above 0: covers the lost import\n"
                    "below 0: makes it larger\n"
                    "↑ / ↓ = technology turned up / down\n"
                    "cross-hatched = DK2's own use\n"
                    f"columns only if ≥ {min_gwh:,.{digits}f} GWh net import lost")
    return fig


def power_shift(energy, year, case, base_case):
    """Natural-direction electricity changes from the existing event-energy cache.

    Keep ALL cable changes, including the cut ones. Net production is supply minus
    use for bidirectional technology groups; own-use groups show use minus supply.
    Storage includes V2G, consistent with the compensation cache. No import-loss
    normalisation, capacity threshold or synthetic balance-residual component.

    Cables are split into GROSS flows: "Import: <cable>" (+ = more flowing into DK2) and
    "Export: <cable>" (+ = more flowing out; hatched like own use, as it takes electricity
    out of DK2). A cut cable DK2 exported on thus shows as export turned down, not as a
    rise in net import. Without gross rows (older energy tables) the net flow is shown
    as "Net import: <cable>". series.attrs["net"] = {cable: (no-outage, case) net import
    GWh} and series.attrs["cut"] = cables the case cuts, for the notes and the CSV.
    """
    data = energy[energy.weather_year.eq(year) & energy.kind.isin(
        ["supply", "use", "link", "import", "export", "storage"])]
    c, b = data[data.case.eq(case)], data[data.case.eq(base_case)]
    if c.empty or b.empty:
        return None
    values = c.groupby(["kind", "group"]).GWh.sum().sub(
        b.groupby(["kind", "group"]).GWh.sum(), fill_value=0)
    colors = c.drop_duplicates("group").set_index("group").color.combine_first(
        b.drop_duplicates("group").set_index("group").color)

    def color(group, default="#a6a6a6"):
        value = colors.get(group)
        return value if isinstance(value, str) and value.startswith("#") else default

    def part(kind):
        return values.xs(kind) if kind in values.index.get_level_values(0) else pd.Series(dtype=float)

    supply, use = part("supply"), part("use")
    out, style = {}, {}
    for group in supply.index.union(use.index):
        own_use = is_own_use(group)
        change = float(supply.get(group, 0) - use.get(group, 0))
        out[group] = -change if own_use else change
        style[group] = ("#dd2e23", False) if group == SHED else (color(group), own_use)
    gross_in, gross_out = part("import"), part("export")
    if len(gross_in) or len(gross_out):
        for group in gross_in.index.union(gross_out.index):
            out[f"Import: {group}"] = float(gross_in.get(group, 0.0))
            style[f"Import: {group}"] = (color(group), False)
            out[f"Export: {group}"] = float(gross_out.get(group, 0.0))
            style[f"Export: {group}"] = (color(group), True)   # leaves DK2, like own use
    else:
        for group, value in part("link").items():
            out[f"Net import: {group}"] = float(value)
            style[f"Net import: {group}"] = (color(group), False)
    for group, value in part("storage").items():
        out[group], style[group] = float(value), (color(group, "#7f7f7f"), False)
    series = pd.Series(out, dtype=float)
    series = series[(series != 0) | ~series.index.str.startswith(("Import: ", "Export: "))]

    def net(frame):
        rows = frame[frame.kind.eq("link")]
        return rows.groupby("group").GWh.sum() if len(rows) else pd.Series(dtype=float)
    before, after = net(b), net(c)
    series.attrs["net"] = {g: (float(before.get(g, 0.0)), float(after.get(g, 0.0)))
                           for g in before.index.union(after.index)}
    cut = energy[energy.weather_year.eq(year) & energy.case.eq(case) & energy.kind.eq("cut")]
    series.attrs["cut"] = sorted(cut.group.unique())
    return series, style


def power_plot(results, cases, labels, solved, span):
    # Lazy import: fuel compensation also imports shared constants from this module.
    from scripts.plot_fuel_compensation import shift_plot

    positions = x_positions(cases)
    fig = shift_plot(results, cases, labels, solved, span, "electricity output and use",
                     positions=positions,
                     legend_title="each technology in its own direction\n"
                                  "cross-hatched = DK2's own use or export\n"
                                  "(above 0 = more demand / more export)\n"
                                  "Import / Export = gross cable flows")
    ax = fig.axes[0]
    ax.set_xticks([positions[c] for c in cases], case_ticks(cases, labels), fontsize=8.5)
    # each cut cable: its net import before and after, so a stopped export is explicit
    notes = {c: "\n".join(f"{g.split(' (')[0]} cut:\nnet {b:+,.0f} → {a:+,.0f}"
                          for g, (b, a) in r[0].attrs.get("net", {}).items()
                          if g in r[0].attrs.get("cut", []))
             for c, r in results.items() if r}
    if any(notes.values()):
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.18 * (hi - lo))
        for c, text in notes.items():
            if text:
                ax.text(positions[c], 0.995, text, transform=ax.get_xaxis_transform(),
                        ha="center", va="top", fontsize=6.5, color="#4d4d4d")
        ax.text(1.01, 0.0, "cut: net import of the cut cable (GWh)\n"
                           "no outage → case; − = DK2 exported",
                transform=ax.transAxes, ha="left", va="bottom", fontsize=7.5,
                color="#4d4d4d")
    return fig


def heat_shift(energy, year, case, base_case):
    """Change of the region's heat production per source vs the same-year base case over
    the window (GWh, case minus base, natural signs: + = turned up, - = turned down).
    All heat buses of the region (district heating and households). Heat demand is fixed
    in the model, so what goes up equals what goes down; the small rest is heat storage
    (net discharge), heat shedding or a demand change (shown as 'Heat demand', + = more).
    Returns (Series group -> GWh, {group: (color, hatched)}) or None (base not solved)."""
    def cell(c):
        e = energy[(energy.weather_year == year) & (energy.case == c) & (energy.kind == "heat")]
        return e.set_index("group").GWh, e.set_index("group").color

    if not ((energy.weather_year == year) & (energy.case == base_case)
            & (energy.kind == "heat")).any():
        return None
    (c, colors), (b, _) = cell(case), cell(base_case)
    d = c.sub(b, fill_value=0.0)
    if HEAT_DEMAND in d:  # injection is negative for a demand: + = more demand
        d[HEAT_DEMAND] = -d[HEAT_DEMAND]
    style = {}
    for g in d.index:
        col = colors.get(g)
        col = col if isinstance(col, str) and col else "#9e9e9e"
        style[g] = (("#dd2e23", False) if g == SHED else
                    ("#a6a6a6", True) if g == HEAT_DEMAND else
                    (col, g in HEAT_ELECTRIC))
    return d, style


def heat_plot(results, cases, labels, solved, span, min_frac=0.01, min_inside=0.05):
    """One column per outage case: change of heat production per source (GWh, case minus
    same-year no-outage case, over the event window `span`), natural signs (above 0
    turned up, below 0 turned down). Heat demand is fixed, so up and down balance.
    Hatched = electric heat (heat pumps, resistive heaters), i.e. the electricity use the
    compensation plot shows turned down. Sources below min_frac of the largest column are
    merged."""
    res = {c: r for c, r in results.items() if r}
    # small floor (1 MWh): a 1-hour outage shifts well under 1 GWh of heat, but a whole
    # figure below 1 MWh is "no change" (solver noise), not a zoomed-in axis
    scale = max([1e-3] + [max(r[0][r[0] > 0].sum(), -r[0][r[0] < 0].sum())
                          for r in res.values()])
    digits = 0 if scale >= 20 else 1 if scale >= 2 else 2   # GWh text for short events
    # electric heat is never merged away (any change above 1 MWh is shown)
    keep = {g for r in res.values() for g, v in r[0].items()
            if abs(v) >= min_frac * scale or (g == SHED and v > 0)
            or (g in HEAT_ELECTRIC and abs(v) >= 1e-3)}
    style = {g: st for r in res.values() for g, st in r[1].items()}
    style[OTHER_HEAT] = ("#e0e0e0", False)
    merged = {}
    for c, r in res.items():
        s = r[0]
        small = s[~s.index.isin(keep)]
        merged[c] = pd.concat([s[s.index.isin(keep)],
                               pd.Series({OTHER_HEAT: small.sum()})
                               if len(small) and abs(small.sum()) >= 0.005 * scale
                               else pd.Series(dtype=float)])
    order = sorted({g for s in merged.values() for g in s.index},
                   key=lambda g: (HEAT_ORDER.index(g) if g in HEAT_ORDER else
                                  len(HEAT_ORDER) - 2.5, g))

    pos = x_positions(cases)
    fig, ax = plt.subplots(figsize=(12.5, 6.2), constrained_layout=True)
    tops, bottoms, notes = [0.0], [0.0], []
    for case in cases:
        x = pos[case]
        if case not in solved or case not in merged:
            notes.append((x, "not solved"))
            continue
        s = merged[case]
        if s.abs().max() < 0.005 * scale:
            notes.append((x, "no change"))
            continue
        up, down = 0.0, 0.0
        for g in order:
            v = float(s.get(g, 0.0))
            if v == 0:
                continue
            col, hatched = style[g]
            bottom = up if v > 0 else down + v
            ax.bar(x, abs(v), bottom=bottom, width=0.7, color=col, lw=0.8,
                   edgecolor="#7f0000" if g == SHED else "white",
                   hatch="////" if g == SHED else ("xx" if hatched else None), label=g)
            if abs(v) >= min_inside * scale:
                ax.text(x, bottom + abs(v) / 2, f"{v:+,.{digits}f}",
                        ha="center", va="center", fontsize=8,
                        color=_text_color(col if col.startswith("#") else "#9e9e9e"))
            if v > 0:
                up += v
            else:
                down += v
        electric = float(s.reindex(list(HEAT_ELECTRIC)).fillna(0.0).sum())
        note = f"electric heat\n{electric:+,.{digits}f} GWh"
        ax.text(x, up + 0.02 * scale, note, ha="center", va="bottom", fontsize=7.5)
        tops.append(up)
        bottoms.append(down)

    lo, hi = min(bottoms), max(tops)
    height = max(hi - lo, scale * 0.1) if hi > lo else 1.0   # 1.0: nothing drawn
    ax.set_ylim(lo - 0.08 * height if lo < 0 else 0, hi + 0.2 * height)
    for x, text in notes:  # in the upper half, clear of the zero line
        ax.text(x, ax.get_ylim()[1] * 0.45, text, ha="center", va="center", rotation=90,
                fontsize=9, color="#8a8a8a")
    xs = sorted(pos.values())
    for a, b in zip(xs, xs[1:]):
        if b - a > 1:
            ax.axvline((a + b) / 2, color="#9e9e9e", lw=0.8, ls=":")
    ax.axhline(0, color="#1a1a1a", lw=0.8)
    ax.set_xticks([pos[c] for c in cases], case_ticks(cases, labels), fontsize=8.5)
    ax.set_xlim(min(xs) - 0.6, max(xs) + 0.6)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.{digits}f}"))
    ax.set_ylabel("change in heat production vs same-year no-outage case\n"
                  f"(GWh, {span}; above 0 turned up · below 0 turned down)")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    handles = {lab: h for h, lab in zip(*ax.get_legend_handles_labels())}
    shown = [g for g in reversed(order) if g in handles]
    ax.legend([handles[g] for g in shown], shown, loc="upper left", bbox_to_anchor=(1.01, 1.0),
              frameon=False, fontsize=8.5, title_fontsize=8,
              title="all heat in DK2 (district heating + households)\n"
                    "heat demand is fixed: up = down\n"
                    "cross-hatched = heat made from electricity")
    return fig


ENERGY_COLS = ["path", "network_mtime", "window_start", "window_end", "kind", "group", "GWh",
               "color"]


def window_rows(n, region, noise, windows, outages):
    """Energy per window (window_energy + heat + cut rows, as the archived spread plot)."""
    bal = region_balance(n, region, "power", noise)
    hbal = region_balance(n, region, "heat", noise)
    colors = build_colors(n)
    cut = cut_groups(n, region, outages)
    out = []
    for start, end in windows:
        e = window_energy(bal, (start, end), colors)
        h = hbal[(hbal.index >= start) & (hbal.index < end)]
        heat = pd.DataFrame({"kind": "heat", "group": h.columns, "GWh": h.sum().to_numpy() / 1e3,
                             "color": [colors.get(g, "") for g in h.columns]})
        cuts = pd.DataFrame({"kind": "cut", "group": cut, "GWh": 0.0, "color": ""})
        out.append(pd.concat([e, heat, cuts], ignore_index=True)
                   .assign(window_start=str(start), window_end=str(end)))
    return pd.concat(out, ignore_index=True)


def collect(cfg, variant, region, noise, cache_csv):
    """-> long energy table: weather_year, duration_hours, case + kind, group, GWh, color.
    Every network is loaded once; the baseline gets one window per duration."""
    from scripts.disruption_scenarios import scenario_definitions

    definitions = scenario_definitions(cfg)
    cache = (pd.read_csv(cache_csv, dtype={"network_mtime": "int64", "color": str},
                         keep_default_na=False, na_values={"GWh": [""]})
             if cache_csv.exists() else pd.DataFrame(columns=ENERGY_COLS))
    if not cache.empty and (not cache.kind.isin(["import", "export"]).any()
                            or cache.group.eq("Power-to-heat").any()):
        print(f"{cache_csv.name} is an older cache (no gross cable flows, or heat pumps and "
              "resistive heaters merged): rebuilding it")
        cache = pd.DataFrame(columns=ENERGY_COLS)
    requests = {}   # path -> {"key", "outages", "uses": [(year, hours, case, start, end)]}
    for cell in event_cells(cfg):
        if cell["variant"] != variant:
            continue
        for case, path in cell["paths"].items():
            if not path.exists():
                continue
            name = None if case == BASE else f"{case}_{cell['hours']}h"
            r = requests.setdefault(str(path), {
                "key": (str(path), path.stat().st_mtime_ns), "uses": [],
                "outages": (definitions[name].get("interconnector_outages") if name else [])})
            r["uses"].append((cell["year"], cell["hours"], case, str(cell["start"]),
                              str(cell["end"])))
    frames, fresh = [], []
    for path, r in requests.items():
        key = r["key"]
        have = cache[(cache.path == key[0]) & (cache.network_mtime == key[1])]
        needed = sorted({(s, e) for _, _, _, s, e in r["uses"]})
        missing = [w for w in needed
                   if not ((have.window_start == w[0]) & (have.window_end == w[1])).any()]
        if missing:
            print(f"loading {path}")
            rows = window_rows(pypsa.Network(path), region, noise,
                               [(pd.Timestamp(s), pd.Timestamp(e)) for s, e in missing],
                               r["outages"]).assign(path=key[0], network_mtime=key[1])
            fresh.append(rows[ENERGY_COLS])
            have = pd.concat([have, rows[ENERGY_COLS]], ignore_index=True)
        for year, hours, case, s, e in r["uses"]:
            w = have[(have.window_start == s) & (have.window_end == e)]
            frames.append(w.assign(weather_year=year, duration_hours=hours, case=case))
    if fresh:
        cache = pd.concat([cache] + fresh, ignore_index=True)
        cache.to_csv(cache_csv, index=False)
    cols = ["weather_year", "duration_hours", "case", "kind", "group", "GWh", "color"]
    return (pd.concat(frames, ignore_index=True)[cols] if frames
            else pd.DataFrame(columns=cols))


def main(*config_paths, variant=None):
    cfg = load_config(config_paths or CONFIGS)["disruption"]
    if cfg["campaign"] != "interconnector":
        raise ValueError("Load config.interconnector_disruption.yaml after the common config.")
    opts = cfg.get("plotting", {})
    region, label = opts.get("region", "DK0 0AC"), opts.get("region_label", "DK2")
    noise = float(opts.get("shed_noise_mw", 0.1))
    labels = opts.get("case_labels") or {}
    variant = str(variant or cfg["default_variant"])
    if variant not in map(str, cfg["variants"]):
        raise ValueError(f"Unknown variant: {variant}")
    cfg = {**cfg, "variants": {k: v for k, v in cfg["variants"].items() if str(k) == variant}}
    fig_dir = Path(cfg["output_root"]) / cfg["campaign"] / "plots" / "compensation"
    fig_dir.mkdir(parents=True, exist_ok=True)

    energy = collect(cfg, variant, region, noise, fig_dir / f"window_energy_{label}_{variant}.csv")
    if energy.empty:
        print(f"nothing solved yet for {variant}")
        return
    windows = {(c["year"], c["hours"]): (c["start"], c["end"]) for c in event_cells(cfg)
               if c["variant"] == variant}
    comp_rows, heat_rows, power_rows = [], [], []
    for year in ordered_years(cfg):
        for hours in sorted(int(h) for h in energy.duration_hours.unique()):
            e = energy[(energy.weather_year == year) & (energy.duration_hours == hours)]
            if e.empty or not (e.case == BASE).any():
                continue
            start, end = windows[(year, hours)]
            span = (f"{duration_label(hours)} outage, {start:%d %b} – "
                    f"{end - pd.Timedelta(hours=1):%d %b}")
            cases = list(dict.fromkeys(c for c in e.case if c != BASE))
            if not cases:
                continue
            solved = set(e.case)
            min_gwh = COMP_MIN_GWH * hours / 2160
            stem = f"{label}_{variant}_{year}_{hours}h"

            results = {c: compensation(e, year, c, BASE) for c in cases if c in solved}
            for c, r in results.items():
                if r:
                    comp_rows += [{"weather_year": year, "duration_hours": hours, "case": c,
                                   "component": k, "GWh": v,
                                   "direction": r["direction"].get(k, ""),
                                   "share_pct": v / r["lost"] * 100 if r["lost"] >= min_gwh
                                   else np.nan, "lost_import_GWh": r["lost"]}
                                  for k, v in r["comp"].items()]
            fig = comp_plot(results, cases, labels, solved, span, min_gwh)
            fig.savefig(fig_dir / f"compensation_{stem}.png", dpi=200, bbox_inches="tight")
            plt.close(fig)

            results = {c: power_shift(e, year, c, BASE) for c in cases if c in solved}
            base_row = {"variant": variant, "weather_year": year, "duration_hours": hours,
                        "event_start": start, "event_end": end}
            for c, r in results.items():
                if not r:
                    continue
                cut = r[0].attrs.get("cut", [])
                power_rows += [{**base_row, "case": c, "technology": group, "GWh": value,
                                "is_use": r[1][group][1], "in_figure": True,
                                "cut": group.split(": ", 1)[-1] in cut}
                               for group, value in r[0].items()]
                # net import change per cable (not drawn: the figure shows gross flows)
                power_rows += [{**base_row, "case": c, "technology": f"Net import: {g}",
                                "GWh": a - b, "is_use": False, "in_figure": False,
                                "cut": g in cut, "net_import_no_outage_GWh": b,
                                "net_import_case_GWh": a}
                               for g, (b, a) in r[0].attrs.get("net", {}).items()]
            fig = power_plot(results, cases, labels, solved, span)
            for suffix in ("png", "svg"):
                fig.savefig(fig_dir / f"power_shift_{stem}.{suffix}", dpi=200, bbox_inches="tight")
            plt.close(fig)

            results = {c: heat_shift(e, year, c, BASE) for c in cases if c in solved}
            heat_rows += [{"weather_year": year, "duration_hours": hours, "case": c,
                           "source": g, "GWh": v}
                          for c, r in results.items() if r for g, v in r[0].items()]
            fig = heat_plot(results, cases, labels, solved, span)
            fig.savefig(fig_dir / f"heat_shift_{stem}.png", dpi=200, bbox_inches="tight")
            plt.close(fig)
            print(f"wrote compensation_{stem}.png, power_shift_{stem}.png/.svg and heat_shift_{stem}.png")
    pd.DataFrame(comp_rows).round(3).to_csv(fig_dir / f"compensation_{label}_{variant}.csv",
                                            index=False)
    pd.DataFrame(heat_rows).round(3).to_csv(fig_dir / f"heat_shift_{label}_{variant}.csv",
                                            index=False)
    pd.DataFrame(power_rows).to_csv(fig_dir / f"power_shift_{label}_{variant}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("configs", nargs="*", default=CONFIGS)
    parser.add_argument("--variant", help="Network variant; default: disruption.default_variant")
    args = parser.parse_args()
    main(*args.configs, variant=args.variant)
