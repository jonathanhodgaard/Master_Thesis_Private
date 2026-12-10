# SPDX-License-Identifier: MIT
"""What happens during a fuel shortage, and why does DK2 shed? What covers the energy the
cut plants no longer deliver, per fuel case and event duration.

The fuel-campaign version of the compensation plot in plot_compensation.py. Standalone
(not part of the Snakemake workflow), network variant disruption.default_variant (2025),
overridable with --variant. The duration-plot runner invokes every configured variant.
Event durations: plotting.fuel_compensation.duration_hours (default [2160] = 90 days
only; networks of other durations are not read).
Two figures per weather year and event duration, one column per fuel case (oil, gas,
biomass x capacity cut), each compared with the same weather year's no-disruption run
over the SAME event hours:

  electricity     DK2's power buses (AC + low voltage)
  district_heat   DK2's urban central heat bus only (rural and urban decentral heat are
                  left out: they shed anyway by construction of the household heat model)

  100 %  = the energy the cut plants no longer deliver to those buses: the DK2 links that
           burn the cut fuel (n.meta["fuel_link_disruptions"], e.g. gas CHPs and gas
           boilers for a gas cut), no-disruption run minus case, over the event window.
  above 0 covers it: imports per cable, other local plants turned up, own use turned down
           (cross-hatched, e.g. heat pumps), storage, load shedding (red, hatched)
  below 0 makes it larger (e.g. more resistive heating to replace lost district heat)
Next to each compensation figure, a shift figure in GWh (power_shift for electricity,
heat_shift for district heat): the change of every technology vs the no-disruption run
over the event window, in its own direction (above 0 turned up, below 0 turned down; the
cut plants show as turned down, own use cross-hatched). Cables are split into gross
"Import: <cable>" and "Export: <cable>" (export cross-hatched), so less export never
shows as more import. No 100 % basis, so every fuel case gets a column, also oil.

Columns only when the lost output is at least 100 GWh x (event hours / 2160), as in the
interconnector plot; smaller losses (e.g. oil, which DK2 hardly burns for power or
district heat) get a note with their GWh instead.

Energy per component and event window is cached in the CSV below; a network is only
reloaded when it is new or its file changed. Run from the repository root, config files
merged in order (common file first)::

    python scripts/plot_fuel_compensation.py config/config.disruption_common.yaml config/config.fuel_disruption.yaml

Output: {output_root}/fuel/plots/compensation/
    fuel_compensation_<label>_<kind>_<variant>_<year>_<hours>h.png
    fuel_power_shift_<label>_<variant>_<year>_<hours>h.png   electricity, GWh
    fuel_heat_shift_<label>_<variant>_<year>_<hours>h.png    district heat, GWh
    fuel_compensation_<label>_<variant>.csv          plotted values (compensation)
    fuel_shift_<label>_<variant>.csv                 plotted values (shift figures)
    component_energy_<label>_<variant>.csv           cache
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
    BASE, case_label, duration_label, event_cells, load_config, ordered_years,
)
from scripts.outage_helpers import (  # noqa: E402
    ELECTRIC_HEAT, NON_SOURCE_GROUPS, POWER_CARRIERS, SUPPLY_ORDER, USE_ORDER, build_colors, group_of,
    injections, is_interconnector, region_buses,
)
from scripts.plot_compensation import (  # noqa: E402
    ARROW, COMP_MIN_GWH, OTHER, SHED, _text_color, comp_order,
)

CONFIGS = ["config/config.disruption_common.yaml", "config/config.fuel_disruption.yaml"]
# kind -> (bus carriers, grouping rules of outage_helpers, figure title, unit of the loss)
KINDS = {
    "electricity": (POWER_CARRIERS, "power", "Electricity", "electricity"),
    "district_heat": (["urban central heat"], "heat", "District heating (urban central heat)",
                      "district heat"),
}
GROUP_GAP = 0.6
DEFAULT_HOURS = [2160]   # 90-day events only (plotting.fuel_compensation.duration_hours)
ENERGY_COLS = ["path", "network_mtime", "window_start", "window_end", "kind", "column",
               "group", "cut", "net_GWh", "pos_GWh", "neg_GWh", "color"]


def cut_links(n):
    """Names of the links the fuel cut restricts (empty for the no-disruption run)."""
    return {str(r["link"]) for r in (n.meta.get("fuel_link_disruptions") or [])}


def component_rows(n, region, noise, windows):
    """Energy per component on the region's buses of each kind, per window (GWh):
    net (+ = into the buses), pos = hours into the buses, neg = hours out (as a positive
    number). Load shedding hours at or below `noise` MW count as 0, as in region_balance."""
    colors = build_colors(n)
    cut = cut_links(n)
    out = []
    for kind, (carriers, rules, _, _) in KINDS.items():
        inj, meta = injections(n, region_buses(n, region, carriers))
        groups = meta.apply(group_of, axis=1, kind=rules, region=region)
        keep = groups.ne("internal").to_numpy()
        inj, meta, groups = inj.loc[:, keep], meta[keep], groups[keep]
        shed = groups.eq(SHED).to_numpy()
        inj.loc[:, shed] = inj.loc[:, shed].where(inj.loc[:, shed] > noise, 0.0)
        names = [c.split("::", 1)[1] for c in inj.columns]
        is_cut = [m.component == "Link" and name in cut
                  for (_, m), name in zip(meta.iterrows(), names)]
        for start, end in windows:
            w = inj[(inj.index >= start) & (inj.index < end)]
            out.append(pd.DataFrame({
                "window_start": str(start), "window_end": str(end), "kind": kind,
                "column": inj.columns, "group": groups.to_numpy(), "cut": is_cut,
                "net_GWh": w.sum().to_numpy() / 1e3,
                "pos_GWh": w.clip(lower=0).sum().to_numpy() / 1e3,
                "neg_GWh": -w.clip(upper=0).sum().to_numpy() / 1e3,
                "color": [colors.get(g, "") for g in groups]}))
    return pd.concat(out, ignore_index=True)


def collect(cfg, variant, durations, region, noise, cache_csv):
    """-> long table: weather_year, duration_hours, case + the component columns.
    Every network is loaded once; the baseline gets one window per duration."""
    cache = (pd.read_csv(cache_csv, dtype={"network_mtime": "int64", "color": str},
                         keep_default_na=False, na_values={c: [""] for c in
                                                           ("net_GWh", "pos_GWh", "neg_GWh")})
             if cache_csv.exists() else pd.DataFrame(columns=ENERGY_COLS))
    if not cache.empty and cache.group.eq("Power-to-heat").any():
        print(f"{cache_csv.name} merges heat pumps and resistive heaters (older cache): rebuilding it")
        cache = pd.DataFrame(columns=ENERGY_COLS)
    if not cache.empty:
        cache["cut"] = cache.cut.astype(str).eq("True")
    requests = {}   # path -> {"key", "uses": [(year, hours, case, start, end)]}
    for cell in event_cells(cfg):
        if cell["variant"] != variant or cell["hours"] not in durations:
            continue
        for case, path in cell["paths"].items():
            if not path.exists():
                continue
            r = requests.setdefault(str(path), {"key": (str(path), path.stat().st_mtime_ns),
                                                "uses": []})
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
            rows = component_rows(pypsa.Network(path), region, noise,
                                  [(pd.Timestamp(s), pd.Timestamp(e)) for s, e in missing]
                                  ).assign(path=key[0], network_mtime=key[1])[ENERGY_COLS]
            fresh.append(rows)
            have = pd.concat([have, rows], ignore_index=True)
        for year, hours, case, s, e in r["uses"]:
            w = have[(have.window_start == s) & (have.window_end == e)]
            frames.append(w.assign(weather_year=year, duration_hours=hours, case=case))
    if fresh:
        cache = pd.concat([cache] + fresh, ignore_index=True)
        cache.to_csv(cache_csv, index=False)
    cols = ["weather_year", "duration_hours", "case", "kind", "column", "group", "cut",
            "net_GWh", "pos_GWh", "neg_GWh", "color"]
    return (pd.concat(frames, ignore_index=True)[cols] if frames
            else pd.DataFrame(columns=cols))


def is_own_use(e, group):
    """Does the group only use energy on these buses? Heat pumps and resistive heaters use
    electricity but supply heat, so for them the energy flows in `e` decide."""
    if group in ELECTRIC_HEAT:
        flows = e[e.group == group]
        return bool(flows.neg_GWh.sum() > flows.pos_GWh.sum())
    return group in USE_ONLY


def compensation(e, case):
    """What covers the energy the cut plants no longer deliver, vs the no-disruption run
    over the same window (GWh, case minus baseline). e: one kind, weather year and
    duration, baseline and cases.

    lost = baseline minus case net injection of the cut links (the case's cut set, also
    looked up in the baseline). The bus balance gives lost = sum of the contributions:
      Import: <cable>  change of the net import on the cable
      <group>          change of production minus change of use (cut links left out)
      Storage          change of the net discharge (storage and V2G)
      Load shedding    change of load shedding
    Returns dict(lost, comp, direction, style) like plot_compensation.compensation, or
    None if the case has no cut links on these buses or the baseline is missing."""
    c, b = e[e.case == case], e[e.case == BASE]
    if b.empty or c.empty:
        return None
    cut = set(c.column[c.cut])
    base = b.set_index("column")
    case_ = c.set_index("column")
    cols = case_.index.union(base.index)
    num = ["net_GWh", "pos_GWh", "neg_GWh"]
    d = case_[num].reindex(cols).fillna(0.0) - base[num].reindex(cols).fillna(0.0)
    group = case_.group.combine_first(base.group)
    color = case_.color.combine_first(base.color)
    is_cut = d.index.isin(list(cut))
    lost = float(-d.net_GWh[is_cut].sum())
    rest, g_rest = d[~is_cut], group[~is_cut]

    def col(g, default="#9e9e9e"):
        v = color[group == g]
        v = v[v.astype(str).str.startswith("#")]
        return v.iloc[0] if len(v) else default

    comp, direction, style = {}, {}, {}
    storage = 0.0
    for g, part in rest.groupby(g_rest):
        if is_interconnector(g):
            v = float(part.net_GWh.sum())
            comp[f"Import: {g}"], style[f"Import: {g}"] = v, (col(g), False)
            direction[f"Import: {g}"] = "up" if v >= 0 else "down"
        elif g in NON_SOURCE_GROUPS:
            storage += float(part.net_GWh.sum())
        else:
            ds, du = float(part.pos_GWh.sum()), float(part.neg_GWh.sum())
            if abs(ds - du) < 1e-9 and abs(ds) < 1e-9:
                continue
            comp[g] = ds - du
            use_group = is_own_use(e, g) or (g in USE_ORDER and g not in SUPPLY_ORDER)
            main = du if use_group or abs(du) > abs(ds) else ds
            direction[g] = "up" if main >= 0 else "down"
            style[g] = ("#dd2e23", False) if g == SHED else (col(g, "#a6a6a6"), use_group)
    if storage:
        comp["Storage"], style["Storage"] = storage, ("#7f7f7f", False)
        direction["Storage"] = "up" if storage >= 0 else "down"
    comp = pd.Series(comp, dtype=float)
    residual = lost - comp.sum()
    if abs(residual) > max(0.005 * abs(lost), 0.5):
        comp["Balance residual"] = residual
        direction["Balance residual"], style["Balance residual"] = "", ("#ffffff", False)
    return {"lost": lost, "comp": comp, "direction": direction, "style": style,
            "has_cut": bool(cut)}


def x_positions(cases):
    # one group per fuel, a gap between fuels
    pos, x, last = {}, 0.0, None
    for c in cases:
        fuel = c.split("_")[0]
        if last is not None and fuel != last:
            x += GROUP_GAP
        pos[c], x, last = x, x + 1, fuel
    return pos


def comp_plot(results, cases, labels, solved, span, noun, min_gwh, min_share=1.0,
              min_inside=4.0):
    """As plot_compensation.comp_plot, 100 % = the cut plants' lost output."""
    res = {c: r for c, r in results.items() if r and r["lost"] >= min_gwh}
    digits = 0 if min_gwh >= 10 else 1 if min_gwh >= 1 else 2
    shares = {c: r["comp"] / r["lost"] * 100 for c, r in res.items()}
    keep = {k for s in shares.values() for k, v in s.items()   # electric heat: never merged
            if abs(v) >= min_share or (k == SHED and v > 0)
            or (k in HEAT_ELECTRIC and abs(v) >= 0.01)}
    style = {k: st for r in res.values() for k, st in r["style"].items()}
    style[OTHER] = ("#e0e0e0", False)
    merged = {}
    for c, s in shares.items():
        small = s[~s.index.isin(keep)]
        merged[c] = pd.concat([s[s.index.isin(keep)],
                               pd.Series({OTHER: small.sum()})
                               if len(small) and abs(small.sum()) >= 0.05
                               else pd.Series(dtype=float)])
    order = comp_order({k for s in merged.values() for k in s.index},
                       {k for k, st in style.items() if st[1]})

    pos = x_positions(cases)
    fig, ax = plt.subplots(figsize=(12.5, 6.2), constrained_layout=True)
    tops, bottoms, notes = [100.0], [0.0], []
    for case in cases:
        x, r = pos[case], results.get(case)
        if case not in solved:
            notes.append((x, "not solved"))
            continue
        if not r or not r["has_cut"]:
            notes.append((x, f"no cut plant\non these buses"))
            continue
        if case not in merged:
            lost = r["lost"]
            notes.append((x, f"small loss\n({lost:,.{digits}f} GWh)" if lost > 0 else
                          f"no output lost\n({lost:+,.{digits}f} GWh)"))
            continue
        s, direction = merged[case], r["direction"]
        up, down = 0.0, 0.0
        for g in order:
            v = float(s.get(g, 0.0))
            if v == 0:
                continue
            colr, use_group = style[g]
            bottom = up if v > 0 else down + v
            ax.bar(x, abs(v), bottom=bottom, width=0.7, color=colr, lw=0.8,
                   edgecolor="#7f0000" if g == SHED else "white",
                   hatch="////" if g == SHED else ("xx" if use_group else None), label=g)
            if abs(v) >= min_inside:
                ax.text(x, bottom + abs(v) / 2, f"{ARROW[direction.get(g, '')]} {v:.0f} %",
                        ha="center", va="center", fontsize=8,
                        color=_text_color(colr if colr.startswith("#") else "#9e9e9e"))
            if v > 0:
                up += v
            else:
                down += v
        shed = float(r["comp"].get(SHED, 0.0))
        note = f"lost output\n{r['lost']:,.{digits}f} GWh"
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
    ax.set_xticks([pos[c] for c in cases],
                  [case_label(c, labels).replace(" -", "\n-") for c in cases], fontsize=8.5)
    ax.set_xlim(min(xs) - 0.6, max(xs) + 0.6)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f} %"))
    ax.set_ylabel(f"share of the {noun} the cut plants no longer deliver\n"
                  f"(vs same-year no-disruption run, {span})")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    handles = {lab: h for h, lab in zip(*ax.get_legend_handles_labels())}
    shown = [g for g in reversed(order) if g in handles]
    ax.legend([handles[g] for g in shown], shown, loc="upper left", bbox_to_anchor=(1.01, 1.0),
              frameon=False, fontsize=8.5, title_fontsize=8,
              title="above 0: covers the lost output\n"
                    "below 0: makes it larger\n"
                    "↑ / ↓ = technology turned up / down\n"
                    "cross-hatched = DK2's own use\n"
                    f"columns only if ≥ {min_gwh:,.{digits}f} GWh lost")
    return fig


HEAT_ELECTRIC = ELECTRIC_HEAT   # always shown in heat figures
USE_ONLY = ["Electricity demand", "Heat demand", "EV charging"]
USE_RANK = ["Electricity demand", "Heat demand", *ELECTRIC_HEAT, "EV charging"]
SMALL = "Small changes (merged)"


def shift(e, case):
    """Change per technology vs the no-disruption run over the window (GWh, case minus
    baseline), each in its own direction: + = turned up, - = turned down.
      producers, storage, load shedding   change of net output into the buses
      Import: <cable>                     change of net import
      own use (demand, heat pumps and resistive heaters on the
                                          power buses, EV charging; hatched)   change of use
      Import: <cable> / Export: <cable>   change of the GROSS flow into / out of DK2
                                          (export hatched, like own use: + = more out)
    Cables are split so that less export never shows as more import.
    The cut plants are in their own group (e.g. Biomass CHP turned down).
    Returns (Series name -> GWh, {name: (color, use group)}) or None."""
    c, b = e[e.case == case], e[e.case == BASE]
    if b.empty or c.empty:
        return None
    num = ["net_GWh", "pos_GWh", "neg_GWh"]
    case_, base = c.set_index("column"), b.set_index("column")
    cols = case_.index.union(base.index)
    d = case_[num].reindex(cols).fillna(0.0) - base[num].reindex(cols).fillna(0.0)
    group = case_.group.combine_first(base.group)
    color = case_.color.combine_first(base.color)
    out, style = {}, {}
    for g, part in d.groupby(group):
        col = color[group == g]
        col = col[col.astype(str).str.startswith("#")]
        col = col.iloc[0] if len(col) else "#a6a6a6"
        if is_interconnector(g):   # gross flows: into DK2 and out of DK2
            for name, value, hatched in ((f"Import: {g}", part.pos_GWh.sum(), False),
                                         (f"Export: {g}", part.neg_GWh.sum(), True)):
                if value != 0:
                    out[name], style[name] = float(value), (col, hatched)
            continue
        use = is_own_use(e, g)
        out[g] = float(part.neg_GWh.sum() if use else part.net_GWh.sum())
        style[g] = ("#dd2e23", False) if g == SHED else (col, use)
    return pd.Series(out, dtype=float), style


def shift_order(names, own_use=()):
    def rank(name):
        g = "<interconnectors>" if name.startswith("Import: ") else name
        if name == SHED:
            return (3, 0, name)
        if name in USE_ONLY or (name in ELECTRIC_HEAT and name in own_use):
            return (1, USE_RANK.index(name), name)
        if name.startswith("Export: "):   # flows out of DK2, next to own use
            return (1, len(USE_RANK), name)
        if name == SMALL:
            return (2, 0, name)
        return (0, SUPPLY_ORDER.index(g) if g in SUPPLY_ORDER else len(SUPPLY_ORDER), name)
    return sorted(names, key=rank)


def shift_plot(results, cases, labels, solved, span, what, min_frac=0.01, min_inside=0.05,
               positions=None, legend_title="each technology in its own direction\n"
                                            "cross-hatched = DK2's own use\n"
                                            "(a use above 0 = more demand)"):
    """One column per case: change per technology (GWh, case minus same-year
    no-disruption run over the event window `span`), above 0 turned up, below 0 turned
    down. Cross-hatched = own use (a use turned up is MORE demand). Changes below
    min_frac of the largest column are merged."""
    res = {c: r for c, r in results.items() if r}
    scale = max([1e-3] + [max(r[0][r[0] > 0].sum(), -r[0][r[0] < 0].sum())
                          for r in res.values()])
    digits = 0 if scale >= 20 else 1 if scale >= 2 else 2
    keep = {g for r in res.values() for g, v in r[0].items()   # electric heat: never merged
            if abs(v) >= min_frac * scale or (g == SHED and v > 0)
            or (g in HEAT_ELECTRIC and abs(v) >= 1e-3)}
    style = {g: st for r in res.values() for g, st in r[1].items()}
    style[SMALL] = ("#e0e0e0", False)
    merged = {}
    for c, (s, _) in res.items():
        small = s[~s.index.isin(keep)]
        merged[c] = pd.concat([s[s.index.isin(keep)],
                               pd.Series({SMALL: small.sum()})
                               if len(small) and abs(small.sum()) >= 0.005 * scale
                               else pd.Series(dtype=float)])
    order = shift_order({g for s in merged.values() for g in s.index},
                        {g for g, st in style.items() if st[1]})

    pos = positions if positions is not None else x_positions(cases)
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
            colr, use = style[g]
            bottom = up if v > 0 else down + v
            ax.bar(x, abs(v), bottom=bottom, width=0.7, color=colr, lw=0.8,
                   edgecolor="#7f0000" if g == SHED else "white",
                   hatch="////" if g == SHED else ("xx" if use else None), label=g)
            if abs(v) >= min_inside * scale:
                ax.text(x, bottom + abs(v) / 2, f"{v:+,.{digits}f}", ha="center",
                        va="center", fontsize=8,
                        color=_text_color(colr if colr.startswith("#") else "#9e9e9e"))
            if v > 0:
                up += v
            else:
                down += v
        shed = float(s.get(SHED, 0.0))
        if shed > 0:
            ax.text(x, up + 0.02 * scale, f"shed\n{shed:+,.{digits}f} GWh", ha="center",
                    va="bottom", fontsize=7.5)
        tops.append(up)
        bottoms.append(down)

    lo, hi = min(bottoms), max(tops)
    height = max(hi - lo, scale * 0.1) if hi > lo else 1.0
    ax.set_ylim(lo - 0.08 * height if lo < 0 else 0, hi + 0.2 * height)
    for x, text in notes:
        ax.text(x, sum(ax.get_ylim()) / 2, text, ha="center", va="center", rotation=90,
                fontsize=9, color="#8a8a8a")
    xs = sorted(pos.values())
    for a, b in zip(xs, xs[1:]):
        if b - a > 1:
            ax.axvline((a + b) / 2, color="#9e9e9e", lw=0.8, ls=":")
    ax.axhline(0, color="#1a1a1a", lw=0.8)
    ax.set_xticks([pos[c] for c in cases],
                  [case_label(c, labels).replace(" -", "\n-") for c in cases], fontsize=8.5)
    ax.set_xlim(min(xs) - 0.6, max(xs) + 0.6)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.{digits}f}"))
    ax.set_ylabel(f"change in {what} vs same-year no-disruption run\n"
                  f"(GWh, {span}; above 0 turned up · below 0 turned down)")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    handles = {lab: h for h, lab in zip(*ax.get_legend_handles_labels())}
    shown = [g for g in reversed(order) if g in handles]
    ax.legend([handles[g] for g in shown], shown, loc="upper left", bbox_to_anchor=(1.01, 1.0),
              frameon=False, fontsize=8.5, title_fontsize=8, title=legend_title)
    return fig


def main(*config_paths, variant=None):
    cfg = load_config(config_paths or CONFIGS)["disruption"]
    if cfg["campaign"] != "fuel":
        raise ValueError("Load config.fuel_disruption.yaml after the common config.")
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

    durations = {int(h) for h in (opts.get("fuel_compensation") or {})
                 .get("duration_hours", DEFAULT_HOURS)}
    energy = collect(cfg, variant, durations, region, noise,
                     fig_dir / f"component_energy_{label}_{variant}.csv")
    if energy.empty:
        print(f"nothing solved yet for {variant}")
        return
    windows = {(c["year"], c["hours"]): (c["start"], c["end"]) for c in event_cells(cfg)
               if c["variant"] == variant}
    rows, shift_rows = [], []
    for year in ordered_years(cfg):
        for hours in sorted(int(h) for h in energy.duration_hours.unique()):
            e = energy[(energy.weather_year == year) & (energy.duration_hours == hours)]
            if e.empty or not (e.case == BASE).any() or not (e.case != BASE).any():
                continue
            start, end = windows[(year, hours)]
            span = (f"{duration_label(hours)} fuel cut, {start:%d %b} – "
                    f"{end - pd.Timedelta(hours=1):%d %b}")
            cases = list(dict.fromkeys(c for c in e.case if c != BASE))
            solved = set(e.case)
            min_gwh = COMP_MIN_GWH * hours / 2160
            for kind, (_, _, title, noun) in KINDS.items():
                ek = e[e.kind == kind]
                results = {c: compensation(ek, c) for c in cases}
                for c, r in results.items():
                    if r:
                        rows += [{"weather_year": year, "duration_hours": hours, "kind": kind,
                                  "case": c, "component": k, "GWh": v,
                                  "direction": r["direction"].get(k, ""),
                                  "share_pct": v / r["lost"] * 100 if r["lost"] >= min_gwh
                                  else np.nan, "lost_output_GWh": r["lost"]}
                                 for k, v in r["comp"].items()]
                fig = comp_plot(results, cases, labels, solved, span, noun, min_gwh)
                fig.suptitle(f"{title} in {label}: what covers the output of the cut plants "
                             f"({variant}, weather {year})", fontsize=10)
                png = fig_dir / f"fuel_compensation_{label}_{kind}_{variant}_{year}_{hours}h.png"
                fig.savefig(png, dpi=200, bbox_inches="tight")
                plt.close(fig)
                print(f"wrote {png}")

                # shift: what is turned up and down, in GWh (power_shift / heat_shift)
                shifts = {c: shift(ek, c) for c in cases}
                shift_rows += [{"weather_year": year, "duration_hours": hours, "kind": kind,
                                "case": c, "technology": g, "GWh": v}
                               for c, r in shifts.items() if r for g, v in r[0].items()]
                extra = {} if kind != "electricity" else {"legend_title":
                         "each technology in its own direction\n"
                         "cross-hatched = DK2's own use or export\n"
                         "(above 0 = more demand / more export)\n"
                         "Import / Export = gross cable flows"}
                fig = shift_plot(shifts, cases, labels, solved, span,
                                 "electricity output and use" if kind == "electricity"
                                 else "district heat output and use", **extra)
                fig.suptitle(f"{title} in {label}: what is turned up and down during the fuel "
                             f"cut ({variant}, weather {year})", fontsize=10)
                name = "power_shift" if kind == "electricity" else "heat_shift"
                png = fig_dir / f"fuel_{name}_{label}_{variant}_{year}_{hours}h.png"
                fig.savefig(png, dpi=200, bbox_inches="tight")
                plt.close(fig)
                print(f"wrote {png}")
    pd.DataFrame(rows).round(3).to_csv(fig_dir / f"fuel_compensation_{label}_{variant}.csv",
                                       index=False)
    pd.DataFrame(shift_rows).round(3).to_csv(fig_dir / f"fuel_shift_{label}_{variant}.csv",
                                             index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("configs", nargs="*", default=CONFIGS)
    parser.add_argument("--variant", help="Network variant; default: disruption.default_variant")
    args = parser.parse_args()
    main(*args.configs, variant=args.variant)
