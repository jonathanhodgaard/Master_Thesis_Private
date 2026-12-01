# SPDX-License-Identifier: MIT
"""Which technology sets DK2's electricity price? Price duration curves coloured by the
price-setter of each hour.

Standalone (not part of the Snakemake workflow). Event dates are not fixed: the baseline
analysis picks one window per campaign and duration (event_windows.csv), so all cases of
one duration share the same hours. One figure per network variant, weather year and
duration, with a panel per case of that duration plus the no-outage baseline.

Each panel: the hourly electricity price on DK2's AC bus (plotting.region, default
DK0 0AC) over the event window plus padding on both sides (plotting.price_setter_padding_
hours, default: the event length, at least 1 week and at most 30 days), sorted from the
highest to the lowest hour; every hour is a dot coloured by the unit that sets the price.

Price-setter = a unit running PARTIALLY in that hour (neither off nor at its limit): it
delivers the next MWh, so the price equals its marginal value. If several are partial,
the first in this order is named:
  1. Load shedding            DK2 sheds (price = VoLL x 0.97 on the AC bus)
  2. Cable: <name>            the cable is used but not full: the price is set abroad
  3. Local plant              most expensive partial plant first: Oil, gas turbines,
                              Gas CHP, coal, biomass power, Biomass CHP, Waste CHP, ...
                              (a CHP's electricity price is fuel cost minus heat revenue)
  4. Curtailment (wind/solar) wind or solar curtailed: price ~0
  5. Storage                  battery / V2G discharging partially (future value)
  6. Flexible demand          electric heating, EV charging, electrolysis partially on
                              (their alternative sets what they pay)
  unclear                     none of the above
Units on the low-voltage side (household loads, rooftop solar, V2G, the shedding) only
count while the distribution link is not full; when it is full they set the low-voltage
price, not the AC price.

Filled dots = hours inside the event window (for the baseline: the same hours, no outage);
open dots = padding hours before and after.

Reads {output_root}/base_cases/{variant}/{weather_year}/event_windows.csv and every
network_solved.nc that exists (baseline: base_weather/, cases: {output_root}/{campaign}/
{variant}/{weather_year}/{case}/). Run from the repository root, config files merged in
order (common file first, as for Snakemake)::

    pixi run python scripts/plot_price_setter.py config/config.disruption_common.yaml config/config.interconnector_disruption.yaml
    pixi run python scripts/plot_price_setter.py config/config.disruption_common.yaml config/config.fuel_disruption.yaml

Output: {output_root}/{campaign}/plots/price_setter/
    price_setter_<label>_<variant>_<weather year>_<hours>h.png   one panel per case
    price_setter_<label>_hourly.csv     price, price-setter, in-event flag per hour and cell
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
from scripts.outage_helpers import (  # noqa: E402
    COLOR_OVERRIDES, INTERCONNECTOR_NAMES, POWER_RULES, build_colors, missing_demand,
    region_balance,
)
from scripts.plot_disruption_spread import load_config  # noqa: E402

CONFIGS = ["config/config.disruption_common.yaml", "config/config.interconnector_disruption.yaml"]
BASE = "base_weather"
LINTHRESH = 10.0                        # EUR/MWh: linear below, logarithmic above
SHED, CURT, STORE, FLEX, UNCLEAR = ("Load shedding", "Curtailment (wind/solar)", "Storage",
                                    "Flexible demand", "unclear")
PLANT_ORDER = ["Oil", "Gas turbines", "Gas CHP", "Coal", "Biomass power", "Biomass CHP",
               "Waste CHP", "Nuclear", "Hydrogen", "Other"]   # most expensive first
FIXED_COLORS = {SHED: "#dd2e23", CURT: "#9ecae1", STORE: "#7f7f7f", FLEX: "#5fb3b3",
                UNCLEAR: "#d9d9d9"}


def group(carrier):
    for pattern, g in POWER_RULES:
        if re.search(pattern, carrier):
            return g
    return "Other"


def duration_label(hours):
    if hours == 168:
        return "1 week"
    if hours % 24 == 0:
        return f"{hours // 24} day" + ("s" if hours > 24 else "")
    return f"{hours} hour" + ("s" if hours > 1 else "")


def case_label(stem, labels):
    """'se_de' -> 'SE + DE', 'gas_66pct' -> 'gas -66 %'; plotting.case_labels wins."""
    if stem in labels:
        return labels[stem]
    if stem == BASE:
        return "no outage"
    fuel = re.fullmatch(r"(.+)_(\d+)pct", stem)
    if fuel:
        return f"{fuel[1]} -{fuel[2]} %"
    return " + ".join(part.upper() for part in stem.split("_"))


def padding_hours(hours, opts):
    pad = opts.get("price_setter_padding_hours")
    return int(pad) if pad is not None else int(min(max(hours, 168), 720))


def event_cells(cfg):
    """One dict per (variant, weather year, duration) whose baseline has event windows:
    variant, year, hours, start, end (end exclusive, model calendar) and paths
    {case stem: network_solved.nc}, baseline first; case stem = case name without the
    duration suffix. All cases of one duration share the window, so they compare 1:1."""
    from scripts.analyse_disruption_windows import select_campaign_windows
    from scripts.disruption_scenarios import scenario_definitions

    campaign = cfg["campaign"]
    if campaign == "baseline":
        raise ValueError("Load a campaign config (interconnector or fuel) after the common one.")
    root = Path(cfg["output_root"])
    cases = scenario_definitions(cfg)
    for variant in cfg["variants"]:
        for year in cfg["weather_years"]:
            base_dir = root / "base_cases" / variant / year
            table = base_dir / "event_windows.csv"
            if not table.exists():
                print(f"no event windows yet: {table}")
                continue
            windows = select_campaign_windows(
                pd.read_csv(table, dtype={"variant": str, "weather_year": str}), campaign)
            for w in windows.sort_values("duration_hours").itertuples():
                hours = int(w.duration_hours)
                paths = {BASE: base_dir / BASE / "network_solved.nc"}
                for case, definition in cases.items():
                    if definition["duration_hours"] == hours:
                        stem = case.removesuffix(f"_{hours}h")
                        paths[stem] = root / campaign / variant / year / case / "network_solved.nc"
                yield {"variant": str(variant), "year": str(year), "hours": hours,
                       "start": pd.Timestamp(w.start), "end": pd.Timestamp(w.end),
                       "paths": paths}


def price_setters(n, region, window):
    """-> DataFrame (price, setter) per hour in the window for the region's AC price."""
    sn = n.snapshots[(n.snapshots >= window[0]) & (n.snapshots < window[1])]
    ac, lv = region, f"{region} low voltage"
    L = n.links
    pmax = n.get_switchable_as_dense("Link", "p_max_pu").loc[sn]
    p0 = n.links_t.p0.loc[sn]

    def tol(cap):
        return np.maximum(1.0, 0.002 * cap)

    def partial(k):
        cap = L.at[k, "p_nom_opt"] * pmax[k]
        return (p0[k] > tol(cap)) & (p0[k] < cap - tol(cap))

    # low voltage counts only while the distribution link is not at its limit
    dist = L.index[(L.carrier == "electricity distribution grid") & (L.bus0 == ac)
                   & (L.bus1 == lv)]
    coupled = pd.Series(True, index=sn)
    for k in dist:
        cap = L.at[k, "p_nom_opt"] * pmax[k]
        coupled &= p0[k] < cap - tol(cap)
    for k in L.index[(L.carrier == "electricity distribution grid") & (L.bus0 == lv)
                     & (L.bus1 == ac)]:
        cap = L.at[k, "p_nom_opt"] * pmax[k]
        coupled &= p0[k] < cap - tol(cap)

    def here(bus):
        return pd.Series(True, index=sn) if bus == ac else coupled

    setter = pd.Series("", index=sn, dtype=object)

    def assign(mask, label):
        m = mask & (setter == "")
        setter[m] = label

    shed = missing_demand(region_balance(n, region, "power")).shed_MW.reindex(sn).fillna(0)
    assign((shed > 0) & coupled, SHED)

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
        assign(part, f"Cable: {name}")

    elec = [ac, lv]
    plants = L.index[L.bus1.isin(elec) & ~L.bus0.isin(elec) & (L.p_nom_opt > 1)
                     & ~L.carrier.str.contains("discharger|V2G|DC|distribution")]
    by_group = {}
    for k in plants:
        m = partial(k) & here(L.at[k, "bus1"])
        g = group(L.at[k, "carrier"])
        by_group[g] = by_group.get(g, False) | m
    for g in PLANT_ORDER + sorted(set(by_group) - set(PLANT_ORDER)):
        if g in by_group:
            assign(by_group[g], g)

    G = n.generators[n.generators.bus.isin(elec)
                     & ~n.generators.carrier.str.contains("shedding")]
    if len(G):
        avail = n.get_switchable_as_dense("Generator", "p_max_pu").loc[sn, G.index] \
            * G.p_nom_opt
        p = n.generators_t.p.reindex(columns=G.index, fill_value=0.0).loc[sn]
        curt = ((avail - p) > 1) & (p > 1)
        mask = curt.loc[:, G.bus == ac].any(axis=1) | (curt.loc[:, G.bus == lv].any(axis=1)
                                                       & coupled)
        assign(mask, CURT)

    for k in L.index[L.carrier.str.contains("discharger|V2G") & L.bus1.isin(elec)
                     & (L.p_nom_opt > 1)]:
        assign(partial(k) & here(L.at[k, "bus1"]), STORE)
    for k in L.index[L.bus0.isin(elec) & ~L.bus1.isin(elec) & (L.p_nom_opt > 1)
                     & ~L.carrier.str.contains("DC|distribution")]:
        assign(partial(k) & here(L.at[k, "bus0"]), FLEX)
    setter[setter == ""] = UNCLEAR
    return pd.DataFrame({"price": n.buses_t.marginal_price.loc[sn, ac], "setter": setter})


def setter_order(names):
    def rank(s):
        if s == SHED:
            return (0, s)
        if s.startswith("Cable"):
            return (1, s)
        if s in PLANT_ORDER:
            return (2, PLANT_ORDER.index(s), s)
        return (3, [CURT, STORE, FLEX, UNCLEAR].index(s) if s in (CURT, STORE, FLEX, UNCLEAR)
                else 9, s)
    return sorted(names, key=rank)


def plot_event(cells, cases, labels, colors, cell, region_label):
    # cells: {case stem: DataFrame(price, setter, inside)}; one panel per case stem
    ncols = 4
    nrows = int(np.ceil(len(cases) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.4 * nrows), sharex=True,
                             sharey=True, constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()
    present = setter_order({s for d in cells.values() for s in d.setter.unique()})
    for ax, case in zip(axes, cases):
        ax.set_title(case_label(case, labels), fontsize=9)
        if case not in cells:
            ax.text(0.5, 0.5, "not solved", transform=ax.transAxes, ha="center",
                    va="center", color="#8a8a8a")
        else:
            d = cells[case].sort_values("price", ascending=False, kind="mergesort").reset_index(drop=True)
            for s in present:
                for inside in (True, False):
                    sub = d[(d.setter == s) & (d.inside == inside)]
                    if sub.empty:
                        continue
                    ax.scatter(sub.index, sub.price, s=4, lw=0.5, zorder=3,
                               color=colors.get(s, "#9e9e9e") if inside else "none",
                               edgecolor=colors.get(s, "#9e9e9e"))
        ax.set_yscale("symlog", linthresh=LINTHRESH, linscale=0.4)
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:,.0f}"))
        ax.grid(color="#e0e0e0", lw=0.5)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    for ax in axes[len(cases):]:
        ax.set_visible(False)
    for ax in axes[::ncols]:
        ax.set_ylabel(f"electricity price {region_label} (€/MWh)", fontsize=8.5)
    for ax in axes[(nrows - 1) * ncols:]:
        ax.set_xlabel(f"hours {cell['shown'][0]:%d %b} – {cell['shown'][1]:%d %b}, "
                      "highest price first", fontsize=8.5)
    fig.suptitle(f"{cell['variant']}, weather {cell['year']}: {duration_label(cell['hours'])} "
                 f"event {cell['start']:%d %b %H:%M} – {cell['end']:%d %b %H:%M} "
                 "(model calendar)", fontsize=10)
    handles = [plt.Line2D([], [], marker="o", ls="", ms=6, color=colors.get(s, "#9e9e9e"),
                          label=s) for s in present]
    handles += [plt.Line2D([], [], marker="o", ls="", ms=6, color="#4d4d4d",
                           label="filled: hour inside the event window"),
                plt.Line2D([], [], marker="o", ls="", ms=6, mfc="none", mec="#4d4d4d",
                           label="open: hour before or after it")]
    fig.legend(handles=handles, loc="outside lower center", ncol=min(len(handles), 6),
               frameon=False, fontsize=8.5, title="price set by", title_fontsize=9)
    return fig


def shown_window(cell, snapshots, opts):
    """Event window plus padding, clipped to the network calendar (end exclusive)."""
    pad = pd.Timedelta(hours=padding_hours(cell["hours"], opts))
    return (max(cell["start"] - pad, snapshots[0]),
            min(cell["end"] + pad, snapshots[-1] + pd.Timedelta(hours=1)))


def main(*config_paths):
    cfg = load_config(config_paths or CONFIGS)["disruption"]
    opts = cfg.get("plotting", {})
    region, label = opts.get("region", "DK0 0AC"), opts.get("region_label", "DK2")
    labels = opts.get("case_labels") or {}
    fig_dir = Path(cfg["output_root"]) / cfg["campaign"] / "plots" / "price_setter"
    fig_dir.mkdir(parents=True, exist_ok=True)

    hourly, colors = [], dict(FIXED_COLORS)
    for cell in event_cells(cfg):
        cases, cells = list(cell["paths"]), {}
        for case, path in cell["paths"].items():
            if not path.exists():
                continue
            print(f"loading {path}")
            n = pypsa.Network(path)
            cell.setdefault("shown", shown_window(cell, n.snapshots, opts))
            bc = build_colors(n)
            colors.update({g: bc[g] for g in PLANT_ORDER if g in bc})
            colors.update({f"Cable: {name}": COLOR_OVERRIDES.get(name, "#5e3c99")
                           for name in INTERCONNECTOR_NAMES.values()})
            d = price_setters(n, region, cell["shown"])
            d["inside"] = (d.index >= cell["start"]) & (d.index < cell["end"])
            cells[case] = d
            hourly.append(d.assign(variant=cell["variant"], weather_year=cell["year"],
                                   duration_hours=cell["hours"], case=case))
        if not cells:
            continue
        fig = plot_event(cells, cases, labels, colors, cell, label)
        png = fig_dir / (f"price_setter_{label}_{cell['variant']}_{cell['year']}_"
                         f"{cell['hours']}h.png")
        fig.savefig(png, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {png}")

    if hourly:
        keys = ["variant", "weather_year", "duration_hours", "case"]
        h = pd.concat(hourly).rename_axis("model_snapshot").reset_index()
        h[keys + ["model_snapshot", "inside", "price", "setter"]].to_csv(
            fig_dir / f"price_setter_{label}_hourly.csv", index=False, float_format="%.2f")
        s = (h.groupby(keys + ["inside", "setter"])
             .agg(hours=("price", "size"), median_price=("price", "median"))
             .reset_index())
        s.to_csv(fig_dir / f"price_setter_{label}_summary.csv", index=False, float_format="%.1f")
        print(s.to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
