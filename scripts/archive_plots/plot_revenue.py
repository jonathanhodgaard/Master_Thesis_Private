# SPDX-License-Identifier: MIT
"""Electricity revenue and profit of DK2's technologies, with scarcity prices replaced by
the cost of the marginal technology.

Standalone (not part of the Snakemake workflow). DK2 = plotting.region (default DK0 0AC).
Event dates are not fixed: the baseline analysis picks one window per campaign and
duration (event_windows.csv), shared by all cases of that duration. One figure per network
variant, weather year, duration and metric, one column per case of that duration plus the
no-outage baseline, all summed over the SAME event hours.

Adjusted price per hour (AC bus):
  - normal hours (price below plotting.heatmap.scarcity_price): the model price
  - scarcity hours (at or above it: DK2 shedding, a neighbour's shortage priced in over
    the cables, or storage carrying a shedding value): replaced by the short-run cost of
    the MOST EXPENSIVE DK2 unit that is running in that hour (output > 1 MW):
        cost = (fuel price + operating cost - sum of other outputs x their price) / eff
    where the other outputs are CO2 (price < 0, so it adds the CO2 cost) and, for CHPs,
    heat (subtracted: the heat revenue lowers the electricity cost). Fuel, heat and CO2
    prices are each bus's median over the normal hours of the event window plus padding
    (as plot_price_setter.py), so a 1-hour event still has stable reference prices and
    scarcity spikes on those buses do not leak in. If no unit runs, the costliest
    available unit is used.

Per technology group (as in the dispatch plots):
  revenue  = adjusted price x electricity delivered (wind, solar, power plants, CHPs,
             storage / V2G discharge)
  profit   = revenue - variable cost: fuel (bus median price) + CO2 + operating cost;
             storage / V2G: minus the cost of the electricity charged
CHPs: only their ELECTRICITY revenue is counted (heat revenue is not), so their revenue
is underestimated and their profit even more (they carry all of their fuel cost).

Figures (stacked column per case; M€ for events of a week or longer, k€ below) and a CSV
in EUR that also holds the revenue at the unadjusted model price:
  {output_root}/{campaign}/plots/revenue/revenue_<label>_<variant>_<year>_<hours>h.png
  {output_root}/{campaign}/plots/revenue/profit_<label>_<variant>_<year>_<hours>h.png
  {output_root}/{campaign}/plots/revenue/revenue_<label>.csv

Run from the repository root, config files merged in order (common file first)::

    pixi run python scripts/plot_revenue.py config/config.disruption_common.yaml config/config.interconnector_disruption.yaml
    pixi run python scripts/plot_revenue.py config/config.disruption_common.yaml config/config.fuel_disruption.yaml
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
from scripts.outage_helpers import POWER_RULES, SUPPLY_ORDER, build_colors  # noqa: E402
from scripts.plot_disruption_spread import _text_color, load_config, x_positions  # noqa: E402
from scripts.plot_price_setter import (  # noqa: E402
    CONFIGS, case_label, duration_label, event_cells, shown_window,
)

DEFAULT_SCARCITY = 1000.0
STORAGE_RE = r"discharger|V2G"
CHP_NOTE = ("CHPs: electricity revenue only (heat revenue not counted) - "
            "their revenue is underestimated")


def group(carrier):
    for pattern, g in POWER_RULES:
        if re.search(pattern, carrier):
            return g
    return "Other"


def ports(links):
    return sorted(int(c[3:]) for c in links.columns if re.fullmatch(r"bus\d+", c))


def cell_economics(n, region, window, scarcity, ref_window):
    """-> (DataFrame group x [revenue, revenue_model_price, cost, profit] in EUR summed over
           window, Series adjusted price, Series model price); reference bus prices are
           medians over the normal hours of ref_window (which contains window)."""
    sn = n.snapshots[(n.snapshots >= window[0]) & (n.snapshots < window[1])]
    ac, lv = region, f"{region} low voltage"
    elec = [ac, lv]
    lam = n.buses_t.marginal_price.loc[sn]
    price = lam[ac]
    normal = price < scarcity
    ref_sn = n.snapshots[(n.snapshots >= ref_window[0]) & (n.snapshots < ref_window[1])]
    ref_lam = n.buses_t.marginal_price.loc[ref_sn]
    ref_normal = ref_lam[ac] < scarcity
    # bus price, normal hours
    ref = ref_lam[ref_normal].median() if ref_normal.any() else ref_lam.median()
    L = n.links
    P = ports(L)
    p0 = n.links_t.p0.loc[sn]
    eff = {i: (n.get_switchable_as_dense("Link", "efficiency" if i == 1 else f"efficiency{i}")
               .loc[sn] if i == 1 or f"efficiency{i}" in L else None) for i in P if i >= 1}

    # producers only: household heat pumps / heaters are links into the LV bus that run
    # backwards (they consume electricity) and are left out
    plants = L.index[L.bus1.isin(elec) & ~L.bus0.isin(elec) & (L.p_nom_opt > 1)
                     & ~L.carrier.str.contains(
                         f"{STORAGE_RE}|DC|distribution|heat pump|resistive heater")]

    def unit_cost(k):
        # EUR per MWh of electricity, reference bus prices
        e1 = float(L.at[k, "efficiency"])
        c = float(ref.get(L.at[k, "bus0"], 0.0)) + float(L.at[k, "marginal_cost"])
        for i in P:
            if i < 2:
                continue
            b = L.at[k, f"bus{i}"]
            if isinstance(b, str) and b and b in ref.index:
                c -= float(ref[b]) * float(L.at[k, f"efficiency{i}"])
        return c / e1

    cost = pd.Series({k: unit_cost(k) for k in plants}, dtype=float)
    running = p0[plants] > 1.0
    costliest = running.mul(cost).where(running).max(axis=1)
    fallback = cost.max() if len(cost) else float(ref_lam[ac][ref_normal].median())
    adj = price.where(normal, costliest.fillna(fallback))

    rows = {}

    def add(g, rev, rev_model, var_cost):
        r = rows.setdefault(g, [0.0, 0.0, 0.0])
        r[0] += rev
        r[1] += rev_model
        r[2] += var_cost

    # wind, solar (and anything else as a generator on DK2's power buses)
    G = n.generators[n.generators.bus.isin(elec) & ~n.generators.carrier.str.contains("shedding")]
    for g in G.index:
        p = n.generators_t.p[g].loc[sn] if g in n.generators_t.p else pd.Series(0.0, index=sn)
        mc = n.get_switchable_as_dense("Generator", "marginal_cost").loc[sn, g]
        add(group(G.at[g, "carrier"]), float((p * adj).sum()), float((p * price).sum()),
            float((p * mc).sum()))
    # power plants and CHPs: electricity out = p0 x eff1; variable cost per MWh input
    for k in plants:
        out = p0[k] * eff[1][k]
        var = p0[k] * (ref.get(L.at[k, "bus0"], 0.0) + L.at[k, "marginal_cost"])
        for i in P:  # CO2 cost (CO2 bus price < 0); heat is NOT credited here
            if i < 2:
                continue
            b = L.at[k, f"bus{i}"]
            if isinstance(b, str) and b and n.buses.at[b, "carrier"] == "co2":
                var = var - p0[k] * float(L.at[k, f"efficiency{i}"]) * ref.get(b, 0.0)
        add(group(L.at[k, "carrier"]), float((out * adj).sum()), float((out * price).sum()),
            float(var.sum()))
    # storage and V2G: revenue = discharge, cost = electricity charged (adjusted price)
    for k in L.index[L.carrier.str.contains(STORAGE_RE) & L.bus1.isin(elec)]:
        out = p0[k] * eff[1][k]
        add(group(L.at[k, "carrier"]), float((out * adj).sum()), float((out * price).sum()),
            0.0)
    for k in L.index[L.bus0.isin(elec) & L.carrier.str.contains(r"battery charger|BEV charger")
                     & L.carrier.str.contains("battery")]:
        add(group(L.at[k, "carrier"]), 0.0, 0.0, float((p0[k] * adj).sum()))
    df = pd.DataFrame(rows, index=["revenue", "revenue_model_price", "cost"]).T
    df["profit"] = df.revenue - df.cost
    df = df[(df.abs() > 50.0).any(axis=1)]   # drop groups below 50 EUR in every column
    return df, adj, price


def order_groups(groups):
    return sorted(groups, key=lambda g: (SUPPLY_ORDER.index(g) if g in SUPPLY_ORDER else 99, g))


def unit_for(hours):
    # M€ for an event of a week or longer, k€ below (a 1-hour event is worth ~0.1 M€)
    return ("M€", 1e6) if hours >= 168 else ("k€", 1e3)


def plot_metric(data, metric, cases, labels, colors, title_note, cell):
    """data: {case stem: DataFrame from cell_economics, already in `unit`}; one stacked
    column per case stem (baseline first)."""
    unit = unit_for(cell["hours"])[0]
    pos = x_positions(cases)
    groups = order_groups({g for d in data.values() for g in d.index})
    fig, ax = plt.subplots(figsize=(12.5, 6.2), constrained_layout=True)
    tops, bottoms = [0.0], [0.0]
    scale = max([1.0] + [d[metric].abs().sum() for d in data.values()])
    for case in cases:
        x = pos[case]
        if case not in data:
            ax.text(x, 0.5, "not solved", transform=ax.get_xaxis_transform(), rotation=90,
                    ha="center", va="center", color="#8a8a8a", fontsize=9)
            continue
        s = data[case][metric]
        up, down = 0.0, 0.0
        for g in groups:
            v = float(s.get(g, 0.0))
            if abs(v) < 1e-9:
                continue
            col = colors.get(g, "#9e9e9e")
            bottom = up if v > 0 else down + v
            hatch = "//" if "CHP" in g else None
            ax.bar(x, abs(v), bottom=bottom, width=0.7, color=col, lw=0.6,
                   edgecolor="white", hatch=hatch, label=g)
            if abs(v) >= 0.05 * scale:
                ax.text(x, bottom + abs(v) / 2, f"{v:,.0f}", ha="center", va="center",
                        fontsize=7.5, color=_text_color(col))
            if v > 0:
                up += v
            else:
                down += v
        total = float(s.sum())
        note = f"{total:,.0f} {unit}"
        if metric == "revenue":   # revenue at the unadjusted model price, as text only
            model = float(data[case]["revenue_model_price"].sum())
            note += f"\n(model price:\n{model:,.0f} {unit})"
        ax.text(x, up + 0.02 * scale, note, ha="center", va="bottom", fontsize=8)
        tops.append(up * 1.12 if metric == "revenue" else up)
        bottoms.append(down)
    lo, hi = min(bottoms), max(tops)
    span = max(hi - lo, 1.0)
    ax.set_ylim(lo - 0.06 * span if lo < 0 else 0, hi + 0.15 * span)
    xs = sorted(pos.values())
    for a, b in zip(xs, xs[1:]):
        if b - a > 1:
            ax.axvline((a + b) / 2, color="#9e9e9e", lw=0.8, ls=":")
    ax.axhline(0, color="#1a1a1a", lw=0.8)
    ax.set_xticks([pos[c] for c in cases],
                  [case_label(c, labels).replace(" + ", " +\n").replace(" -", "\n-")
                   for c in cases], fontsize=8.5)
    ax.set_xlim(min(xs) - 0.6, max(xs) + 0.6)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    what = ("electricity revenue" if metric == "revenue"
            else "profit (electricity revenue - variable cost)")
    ax.set_ylabel(f"{what} of DK2's technologies\n({unit}, {duration_label(cell['hours'])} "
                  f"event {cell['start']:%d %b %H:%M} – {cell['end']:%d %b %H:%M})")
    ax.set_title(f"{cell['variant']}, weather {cell['year']} (model calendar)", fontsize=10)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    handles = {lab: h for h, lab in zip(*ax.get_legend_handles_labels())}
    shown = [g for g in reversed(groups) if g in handles]
    extra = []
    if metric == "revenue":
        title_note += "\n(model price) = total with the scarcity prices"
    ax.legend([handles[g] for g in extra + shown], extra + shown, loc="upper left",
              bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=8.5, title_fontsize=8,
              title=title_note)
    return fig


def main(*config_paths):
    cfg = load_config(config_paths or CONFIGS)["disruption"]
    opts = cfg.get("plotting", {})
    hm = opts.get("heatmap") or {}
    region, label = opts.get("region", "DK0 0AC"), opts.get("region_label", "DK2")
    scarcity = float(hm.get("scarcity_price", DEFAULT_SCARCITY))
    labels = opts.get("case_labels") or {}
    fig_dir = Path(cfg["output_root"]) / cfg["campaign"] / "plots" / "revenue"
    fig_dir.mkdir(parents=True, exist_ok=True)
    note_common = (f"scarcity hours (price ≥ {scarcity:,.0f} €/MWh) priced at the\n"
                   "cost of the most expensive running DK2 unit\n"
                   "hatched = CHP: electricity revenue only,\n"
                   "heat revenue not counted (underestimated)")
    rows, colors = [], {}
    for cell in event_cells(cfg):
        cases, data = list(cell["paths"]), {}
        factor = unit_for(cell["hours"])[1]
        window = (cell["start"], cell["end"])
        tag = f"{cell['variant']} {cell['year']} {cell['hours']}h"
        for case, path in cell["paths"].items():
            if not path.exists():
                continue
            print(f"loading {path}")
            n = pypsa.Network(path)
            colors.update(build_colors(n))
            df, adj, price = cell_economics(n, region, window, scarcity,
                                            shown_window(cell, n.snapshots, opts))
            data[case] = df / factor
            scarce = price >= scarcity
            print(f"  {tag} {case}: {int(scarce.sum())} scarcity hours, replacement price "
                  f"median {adj[scarce].median() if scarce.any() else float('nan'):,.0f} €/MWh")
            rows += [{"variant": cell["variant"], "weather_year": cell["year"],
                      "duration_hours": cell["hours"], "start": cell["start"], "end": cell["end"],
                      "case": case, "group": g,
                      **r.round(0).add_suffix("_EUR").to_dict()}
                     for g, r in df.iterrows()]
        if not data:
            continue
        for metric in ("revenue", "profit"):
            note = note_common + ("\nprofit: minus fuel, CO2 and operating cost;\n"
                                  "CHPs carry all their fuel cost (strongly\n"
                                  "underestimated)" if metric == "profit" else "")
            fig = plot_metric(data, metric, cases, labels, colors, note, cell)
            png = fig_dir / (f"{metric}_{label}_{cell['variant']}_{cell['year']}_"
                             f"{cell['hours']}h.png")
            fig.savefig(png, dpi=200, bbox_inches="tight")
            plt.close(fig)
            print(f"wrote {png}")
    if rows:
        pd.DataFrame(rows).to_csv(fig_dir / f"revenue_{label}.csv", index=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
