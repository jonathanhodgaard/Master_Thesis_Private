# SPDX-License-Identifier: MIT
"""What does each DK2 technology earn in the WHOLE YEAR, after paying its annualised
capex, in each disruption case? Heatmap of the yearly net profit per installed MW.

Standalone (not part of the Snakemake workflow); run by scripts/run_duration_plots.sh
(step `profit`). Event dates come from the baseline analysis (event_windows.csv): one
window per weather year and duration, shared by every case of that duration. The profit
covers the whole simulated year, so effects outside the event are included.
Also supports fuel campaigns (runner step fuelprofit). --variant 2025 --reference-year
selects 2025 and only the configured reference weather year, keeping the same profit
calculation and scarcity-price replacement as for interconnector outages.

Figures (variant plotting.generator_profit.variant, default disruption.default_variant):
one heatmap per weather year and duration in plotting.generator_profit.duration_hours
(default 720 and 2160 h = 30 and 90 days). Rows = DK2 technologies, columns = the
disruption cases; a grey column on the left gives the no-outage profit for reference.
  number           net profit of the year in that case, k€ per MW of electric capacity
  (number), colour change vs no outage, k€ per MW (capex is the same in both: it cancels)

Net profit = short-run profit - annualised capex. Capex = the model's capital_cost
(annuity of a new plant plus fixed O&M) x capacity, also for plants that already exist;
batteries include charger and storage. A CHP's whole capex is divided by its electric MW.

Short-run profit of a unit = every flow in and out valued at its own bus's price, over the
year: electricity (AC price, or the low-voltage price for rooftop solar and home
batteries), heat for CHPs, fuel, CO2, minus the operating cost. Batteries: electricity
discharged minus electricity charged. V2G: electricity sold back minus what that
electricity cost to charge, at the cars' average charging price incl. the charging loss.

Scarcity hours: where an electricity price is at or above the load-shedding price
threshold of that network (disruption_plot_helpers.shedding_price_threshold: 1.1 x the
short-run cost of the most expensive power plant in the whole model, ~290 €/MWh in 2025,
~720 €/MWh in 2035; the same rule as the price-setter plot) it carries the load-shedding
value: no plant can set such a price, so it comes from DK2 shedding, an imported shortage,
or storage / heat carrying the shedding value into a neighbouring hour. The price is then
replaced by the short-run cost of the MOST EXPENSIVE DK2 plant running in that hour (in
those hours every plant runs flat out, so the last one dispatched is the marginal
technology). That plant (usually oil) thus earns nothing from scarcity:
    cost = (fuel price + operating cost - sum of other outputs x their price) / eff
where the other outputs are CO2 (adds its cost) and, for CHPs, heat (lowers the cost).
If no plant runs, the most expensive DK2 plant that exists is used. Fuel, heat and CO2
prices can carry the shedding value too (e.g. the waste burnt in the waste CHP): where one
is at or above the threshold it is replaced by that bus's median over the other
hours, before the plant costs above are computed.

Reads {output_root}/base_cases/{variant}/{weather_year}/event_windows.csv and every
network_solved.nc that exists. Run from the repository root, config files merged in order::

    python scripts/plot_generator_profit.py config/config.disruption_common.yaml config/config.interconnector_disruption.yaml

Output: {output_root}/{campaign}/plots/generator_profit/
    generator_profit_<label>_<variant>_<weather year>_<hours>h.png
    generator_profit_<label>_<variant>.csv     yearly profit and capex (EUR), capacity (MW), net
                                     profit and its change per MW, per technology, case,
                                     weather year and duration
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
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.disruption_plot_helpers import (  # noqa: E402
    BASE, CONFIGS, case_label, duration_label, event_cells, load_config,
    shedding_price_threshold,
)
from scripts.outage_helpers import POWER_RULES  # noqa: E402

DEFAULT_HOURS = [720, 2160]
ROW_ORDER = ["Offshore wind", "Onshore wind", "Solar", "Rooftop solar", "Hydro", "Nuclear",
             "Waste CHP", "Biomass CHP", "Biomass power", "Gas CHP", "Coal", "Gas turbines",
             "Oil", "Hydrogen", "Battery", "EV discharging (V2G)", "Other"]
# diverging: red = earns less, grey = no change, blue = earns more
CMAP = LinearSegmentedColormap.from_list("profit", ["#b8322a", "#f0efec", "#1c5cab"])
CONSUMERS = r"heat pump|resistive heater|BEV charger|DC|distribution|[Ee]lectrolysis"


def group(carrier):
    if carrier == "solar rooftop":
        return "Rooftop solar"
    for pattern, g in POWER_RULES:
        if re.search(pattern, carrier):
            return g
    return "Other"


def ports(links):
    return sorted(int(c[3:]) for c in links.columns if re.fullmatch(r"bus\d+", c))


def link_flows(n, links, sn):
    """{port: DataFrame of p_i (MW, PyPSA sign: negative = delivered to bus_i)}."""
    out = {}
    for i in ports(n.links):
        frame = getattr(n.links_t, f"p{i}", None)
        if frame is None:
            continue
        out[i] = frame.reindex(columns=links, fill_value=0.0).loc[sn].fillna(0.0)
    return out


def normal_prices(n, region, window, scarcity):
    """-> (bus prices over the window with every load-shedding price replaced, see the
    module docstring; hours with a replaced electricity price (bool Series); replaced
    fuel/heat/CO2 prices (bool DataFrame); the DK2 fuel -> electricity plants).
    Also used by plot_reference_duration.py."""
    sn = n.snapshots[(n.snapshots >= window[0]) & (n.snapshots < window[1])]
    ac, lv = region, f"{region} low voltage"
    elec = [ac, lv]
    lam = n.buses_t.marginal_price.loc[sn].copy()
    L, P = n.links, ports(n.links)
    # fuel, heat, CO2 buses can carry the shedding value too (e.g. waste for a CHP that
    # is linked to scarce electricity): such hours get the bus's median normal price
    other = [b for b in lam.columns if b not in elec]
    bad = lam[other] >= scarcity
    normal = lam[other].where(~bad).median()
    if normal.isna().any():   # scarce in every hour of the window: median of the year
        year = n.buses_t.marginal_price[other]
        normal = normal.fillna(year.where(year < scarcity).median())
    lam[other] = lam[other].mask(bad, normal, axis=1)

    # plants that turn a fuel into electricity (CHPs, oil, gas turbines, ...)
    plants = L.index[L.bus1.isin(elec) & ~L.bus0.isin(elec) & (L.p_nom_opt > 1)
                     & ~L.carrier.str.contains(f"{CONSUMERS}|battery|V2G")]
    eff1 = n.get_switchable_as_dense("Link", "efficiency").loc[sn, plants]

    def unit_cost(k):
        # EUR per MWh of electricity in each hour, at the hour's bus prices
        c = lam[L.at[k, "bus0"]] + float(L.at[k, "marginal_cost"])
        for i in P:
            b = L.at[k, f"bus{i}"] if i >= 2 else None
            if isinstance(b, str) and b in lam:
                c = c - float(L.at[k, f"efficiency{i}"]) * lam[b]
        return c / eff1[k]

    cost = pd.DataFrame({k: unit_cost(k) for k in plants}, index=sn)
    running = n.links_t.p0.loc[sn, plants] > 1.0
    costliest = cost.where(running).max(axis=1)
    fallback = cost.max(axis=1)
    replacement = costliest.fillna(fallback)
    scarce = pd.Series(False, index=sn)
    for b in elec:
        hit = lam[b] >= scarcity
        scarce |= hit
        lam.loc[hit, b] = replacement[hit]
    return lam, scarce, bad, plants


def economics(n, region, window, scarcity):
    """-> (DataFrame group x [profit EUR over the window (before capex), capacity MW,
    annualised capex EUR/year], replaced hours, heat check)."""
    lam, scarce, bad, plants = normal_prices(n, region, window, scarcity)
    sn = lam.index
    elec = [region, f"{region} low voltage"]
    L, P = n.links, ports(n.links)

    used = {b for k in plants for i in P
            if isinstance(b := L.at[k, f"bus{i}"], str) and b in bad.columns}
    other_scarce = int(bad[sorted(used)].any(axis=1).sum()) if used else 0

    rows = {}

    def add(g, profit, cap, capex):
        r = rows.setdefault(g, [0.0, 0.0, 0.0])
        r[0] += profit
        r[1] += cap
        r[2] += capex

    G = n.generators[n.generators.bus.isin(elec)
                     & ~n.generators.carrier.str.contains("shedding")]
    for g in G.index:
        p = (n.generators_t.p[g].loc[sn] if g in n.generators_t.p
             else pd.Series(0.0, index=sn))
        mc = n.get_switchable_as_dense("Generator", "marginal_cost").loc[sn, g]
        add(group(G.at[g, "carrier"]), float((p * (lam[G.at[g, "bus"]] - mc)).sum()),
            float(G.at[g, "p_nom_opt"]), float(G.at[g, "p_nom_opt"] * G.at[g, "capital_cost"]))

    # plants: profit = -sum_i p_i x price(bus_i) - operating cost x p0 (all ports)
    flows = link_flows(n, plants, sn)
    for k in plants:
        profit = -float(L.at[k, "marginal_cost"]) * flows[0][k]
        for i, f in flows.items():
            b = L.at[k, f"bus{i}"]
            if isinstance(b, str) and b in lam:
                profit = profit - f[k] * lam[b]
        add(group(L.at[k, "carrier"]), float(profit.sum()),
            float(L.at[k, "p_nom_opt"] * L.at[k, "efficiency"]),
            float(L.at[k, "p_nom_opt"] * L.at[k, "capital_cost"]))

    # batteries / V2G: electricity discharged minus electricity charged; capex of the
    # charger, discharger and (once, with the discharger) the storage behind it
    for k in L.index[L.carrier.str.contains("battery|V2G") & (L.bus0.isin(elec) | L.bus1.isin(elec))
                     & (L.p_nom_opt > 1)]:
        g = group(L.at[k, "carrier"])
        capex = float(L.at[k, "p_nom_opt"] * L.at[k, "capital_cost"])
        if L.at[k, "bus1"] in elec:     # discharger
            out = -n.links_t.p1.loc[sn, k]
            store = n.stores[n.stores.bus == L.at[k, "bus0"]]
            capex += float((store.e_nom_opt * store.capital_cost).sum())
            profit = float((out * lam[L.at[k, "bus1"]]).sum())
            # V2G: the cars charge mostly for driving, so only the electricity sold back
            # is paid for, at the average price of charging (incl. the charging loss)
            cars = L.index[(L.bus1 == L.at[k, "bus0"]) & L.bus0.isin(elec)
                           & L.carrier.eq("BEV charger")]
            stored = -float(n.links_t.p1.loc[sn, cars].sum().sum())
            if stored > 0:
                paid = sum(float((n.links_t.p0.loc[sn, c] * lam[L.at[c, "bus0"]]).sum())
                           for c in cars)
                profit -= paid / stored * float(n.links_t.p0.loc[sn, k].sum())
            add(g, profit, float(L.at[k, "p_nom_opt"] * L.at[k, "efficiency"]), capex)
        else:                           # charger: pays for the electricity
            add(g, -float((n.links_t.p0.loc[sn, k] * lam[L.at[k, "bus0"]]).sum()), 0.0,
                capex)

    df = pd.DataFrame(rows, index=["profit", "capacity_MW", "capex"]).T
    df = df[df.capacity_MW > 1]
    return df, int(scarce.sum()), other_scarce


def number(v):
    """Signed, one decimal; no "-0.0"."""
    v = round(float(v), 1)
    return "0.0" if v == 0 else f"{v:+,.1f}"


def plot_heatmap(table, cases, labels, title, note, baseline_label="no outage"):
    """table: rows = technologies; columns base_keur_per_mw, and per case net / delta
    (k€/MW): net profit in the case, and its change vs the baseline (the colour)."""
    techs = [t for t in ROW_ORDER if t in table.index] + sorted(set(table.index) - set(ROW_ORDER))
    delta = pd.DataFrame({c: table[("delta", c)] for c in cases}).reindex(techs)
    net = pd.DataFrame({c: table[("net", c)] for c in cases}).reindex(techs)
    base = table["base_keur_per_mw"].reindex(techs)

    vals = delta.to_numpy(dtype=float)
    finite = np.abs(vals[np.isfinite(vals)])
    vmax = float(np.percentile(finite, 95)) if finite.size else 1.0
    vmax = max(vmax, 1.0)
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax)

    fig, (ax0, ax) = plt.subplots(
        1, 2, figsize=(1.6 + 1.35 * (len(cases) + 1), 0.9 + 0.5 * len(techs)),
        gridspec_kw={"width_ratios": [1, len(cases)], "wspace": 0.03}, constrained_layout=True)

    # reference column: no-outage profit (text only, grey)
    ax0.imshow(np.zeros((len(techs), 1)), cmap=LinearSegmentedColormap.from_list(
        "g", ["#f7f7f5", "#f7f7f5"]), aspect="auto")
    for r, v in enumerate(base):
        ax0.text(0, r, "–" if not np.isfinite(v) else number(v), ha="center", va="center",
                 fontsize=8.5, color="#3d3d3a")
    ax0.set_xticks([0], [f"{baseline_label}\nnet profit\n(k€/MW)"], fontsize=8.5)
    ax0.set_yticks(range(len(techs)), techs, fontsize=9)

    im = ax.imshow(vals, cmap=CMAP, norm=norm, aspect="auto")
    for r in range(len(techs)):
        for c in range(len(cases)):
            v = vals[r, c]
            if not np.isfinite(v):
                ax.text(c, r, "not solved", ha="center", va="center", fontsize=7,
                        color="#8a8a8a")
                continue
            txt = f"{number(net.iat[r, c])}\n({number(v)})"
            dark = abs(norm(v) - 0.5) > 0.32
            ax.text(c, r, txt, ha="center", va="center", fontsize=7.5,
                    color="#ffffff" if dark else "#1a1a1a")
    ax.set_xticks(range(len(cases)),
                  [case_label(c, labels).replace(" + ", " +\n") for c in cases], fontsize=8.5)
    ax.set_yticks([])
    for a in (ax0, ax):
        a.tick_params(length=0)
        a.xaxis.tick_top()
        for sp in a.spines.values():
            sp.set_visible(False)
        a.set_xticks(np.arange(-0.5, a.get_xlim()[1], 1), minor=True)
        a.set_yticks(np.arange(-0.5, len(techs), 1), minor=True)
        a.grid(which="minor", color="#ffffff", lw=2)
        a.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.01, extend="both")
    cb.set_label(f"change in net profit vs {baseline_label} (k€ per MW)", fontsize=8.5)
    cb.ax.tick_params(labelsize=8)
    fig.suptitle(title, fontsize=10)
    fig.text(0.01, -0.01, note, fontsize=7.5, color="#5c5c58", ha="left", va="top")
    return fig


def main(*config_paths, variant=None, reference_year=False):
    cfg = load_config(config_paths or CONFIGS)["disruption"]
    plotting = cfg.get("plotting", {})
    opts = plotting.get("generator_profit") or {}
    region, label = plotting.get("region", "DK0 0AC"), plotting.get("region_label", "DK2")
    labels = plotting.get("case_labels") or {}
    variant = str(variant or opts.get("variant") or cfg.get("default_variant", "2025"))
    if reference_year:
        year = cfg["default_weather_year"]
        cfg = {**cfg, "weather_years": {year: cfg["weather_years"][year]}}
    durations = [int(h) for h in (opts.get("duration_hours") or DEFAULT_HOURS)]
    baseline_label = "no fuel cut" if cfg["campaign"] == "fuel" else "no outage"
    fig_dir = Path(cfg["output_root"]) / cfg["campaign"] / "plots" / "generator_profit"
    fig_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for cell in event_cells(cfg):
        if cell["variant"] != variant or cell["hours"] not in durations:
            continue
        base_path = cell["paths"][BASE]
        if not base_path.exists():
            print(f"no baseline, skipped: {base_path}")
            continue
        data, scarce, thresholds = {}, {}, {}
        for case, path in cell["paths"].items():
            if not path.exists():
                print(f"not solved yet: {path}")
                continue
            print(f"loading {path}")
            n = pypsa.Network(path)
            scarcity, costliest = shedding_price_threshold(n)
            print(f"  load-shedding price threshold {scarcity:,.0f} €/MWh "
                  f"(1.1 x costliest plant: {costliest})")
            year = (n.snapshots[0], n.snapshots[-1] + pd.Timedelta(hours=1))
            df, n_scarce, other_scarce = economics(n, region, year, scarcity)
            df["net"] = df.profit - df.capex
            if other_scarce:
                print(f"  {other_scarce} hours with a fuel/heat/CO2 price >= {scarcity:,.0f} "
                      "€/MWh at a DK2 plant: replaced by that bus's median normal price")
            data[case], scarce[case], thresholds[case] = df, n_scarce, scarcity
            del n

        cases = [c for c in cell["paths"] if c != BASE]
        base = data[BASE]
        table = pd.DataFrame(index=sorted(set().union(*[d.index for d in data.values()])))
        table["base_keur_per_mw"] = base.net / base.capacity_MW / 1e3
        for case in cases:
            if case in data:
                d = data[case].reindex(table.index)
                diff = d.net - base.net.reindex(table.index)
                cap = base.capacity_MW.reindex(table.index).fillna(d.capacity_MW)
                table[("delta", case)] = diff / cap / 1e3
                table[("net", case)] = d.net / cap / 1e3
            else:
                table[("delta", case)] = np.nan
                table[("net", case)] = np.nan
            for tech in table.index:
                if case in data and tech in data[case].index:
                    rows.append({"variant": cell["variant"], "weather_year": cell["year"],
                                 "duration_hours": cell["hours"], "case": case,
                                 "technology": tech,
                                 "profit_EUR": data[case].at[tech, "profit"],
                                 "base_profit_EUR": base.profit.get(tech, np.nan),
                                 "capacity_MW": data[case].at[tech, "capacity_MW"],
                                 "capex_EUR_per_year": data[case].at[tech, "capex"],
                                 "base_net_keur_per_MW": table.at[tech, "base_keur_per_mw"],
                                 "net_keur_per_MW": table.at[tech, ("net", case)],
                                 "delta_keur_per_MW": table.at[tech, ("delta", case)],
                                 "scarcity_hours_replaced": scarce[case],
                                 "shedding_threshold_EUR_per_MWh": thresholds[case]})

        replaced = ", ".join(f"{case_label(c, labels)} {scarce[c]}" for c in cases
                             if scarce.get(c))
        lo, hi = min(thresholds.values()), max(thresholds.values())
        thr = f"{lo:,.0f}" if round(lo) == round(hi) else f"{lo:,.0f}–{hi:,.0f}"
        note = ("Net profit of the whole year = electricity, heat (CHPs), fuel and CO2 at "
                "their bus prices, minus operating cost and annualised capex (existing plants "
                "too), per MW of electric capacity.\n"
                f"In brackets and as colour: change vs {baseline_label}.\n"
                f"Hours with an electricity price ≥ {thr} €/MWh (load-shedding value: "
                "1.1 × the most expensive plant in the model) are priced at the cost of the "
                "most expensive DK2 plant running"
                + (f" — hours replaced: {replaced}." if replaced else " (none here)."))
        if "EV discharging (V2G)" in table.index:
            note += ("\nV2G: income from electricity sold back to the grid, minus what that "
                     "electricity cost to charge (the cars' average charging price, "
                     "including charging losses).")
        title = (f"Yearly profit after annualised capex of {label}'s technologies – "
                 f"{cell['variant']}, weather {cell['year']}: {duration_label(cell['hours'])} "
                 f"event {cell['start']:%d %b %H:%M} – {cell['end']:%d %b %H:%M} "
                 "(model calendar)")
        fig = plot_heatmap(table, cases, labels, title, note, baseline_label)
        png = fig_dir / (f"generator_profit_{label}_{cell['variant']}_{cell['year']}_"
                         f"{cell['hours']}h.png")
        fig.savefig(png, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {png}")

    if rows:
        out = pd.DataFrame(rows)
        out.to_csv(fig_dir / f"generator_profit_{label}_{variant}.csv", index=False, float_format="%.3f")
        print(out.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("configs", nargs="*")
    parser.add_argument("--variant")
    parser.add_argument("--reference-year", action="store_true", help="Only the configured reference weather year")
    args = parser.parse_args()
    main(*args.configs, variant=args.variant, reference_year=args.reference_year)
