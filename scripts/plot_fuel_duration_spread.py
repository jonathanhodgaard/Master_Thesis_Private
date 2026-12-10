# SPDX-License-Identifier: MIT
"""Spread of shedding across weather years AND event durations, per fuel case: DK2
electricity and DK2 district heat.

The fuel-campaign version of plot_duration_spread.py (which stays as it is for the
interconnector campaign; this script only imports from it). Standalone (not part of the
Snakemake workflow). Per network variant and kind (electricity, district heat), a grid of
panels:
  rows    = peak shedding (MW), energy not served (GWh) and hours with shedding; the last
            two on symlog axes (1 hour to 90 day events span orders of magnitude, and 0
            stays visible)
  columns = the no-disruption baseline (reference), then the fuel cases grouped by fuel
            (oil, gas, biomass x -33/-66/-100 %), a gap between the fuels
  x-axis  = event duration (1 hour, 1 day, 1 week, 30 days, 90 days)
  marks   = one dot per weather year (reference year black), grey min-max bar per duration
  kinds   = electricity: the low-voltage load-shedding generator (all electricity uses)
            district heat: the load-shedding generator on the urban central heat bus
            (rural and urban decentral heat are left out: they shed anyway by
            construction of the household heat model)
WHOLE simulated year (also shedding outside the event), absolute values, hourly shedding
at or below plotting.shed_noise_mw counts as 0: the same numbers as
plot_fuel_shedding_table.py. Each weather year picks its own event windows (the fuel
campaign's heating-stress windows in event_windows.csv).

Bottom panel (linear in every figure, can go below 0): change in the average electricity price (heat
figures: urban central heat price) in DK2
over the OUTAGE HOURS, one dot per weather year, against no outage in the same weather year
and hours; see duration_prices.py. The no-outage column lists the no-outage price per
duration (lowest-highest weather year).

Right-hand axes (last column) show the same values relative to one fixed number per
variant, from its no-disruption network of the reference weather year:
  electricity   peak: % of DK2 peak total electricity demand (as plot_duration_spread.py);
                energy: % of DK2 annual electricity demand; hours: % of the year
  district heat peak: % of DK2 peak district heat demand; energy: % of DK2 annual
                district heat demand; hours: % of the year
A second figure per variant and kind shows only the reference and the three -100 % cases
(plotting.fuel_duration_spread.focus_pct, default 100), with wider columns. Every figure
is also written with linear y-axes (suffix _linear), easier to read off than symlog.

Metrics are cached in the CSV below; a network is only reloaded when it is new or its file
changed. Run from the repository root, config files merged in order (common file first)::

    python scripts/plot_fuel_duration_spread.py config/config.disruption_common.yaml config/config.fuel_disruption.yaml

Output: {output_root}/fuel/plots/duration_spread/
    fuel_duration_spread_<label>_<kind>_<variant>.png            all fuel cases
    fuel_duration_spread_<label>_<kind>_<variant>_<pct>pct.png    reference + -<pct> % cases
    ..._linear.png                       the same two figures with linear y-axes
    fuel_duration_spread_<label>.csv     one row per variant, weather year, case, duration, kind
    fuel_duration_spread_<label>_price_changes.csv  prices and changes (EUR/MWh, %) per run
    duration_prices_<label>.csv                     average prices (cache)
    fuel_duration_spread_<label>_references.csv     the 100 % values of the right-hand axes
"""
import gc
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pypsa

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.disruption_plot_helpers import (  # noqa: E402
    BASE, YEAR_COLORS, case_label, event_cells, load_config, ordered_years,
)
from scripts.duration_prices import (  # noqa: E402
    PRICE, add_prices, collect_prices, panel_label, price_limits, write_base_prices,
)
from scripts.outage_helpers import missing_demand, region_balance  # noqa: E402
from scripts.plot_duration_spread import LINTHRESH, short_label  # noqa: E402

CONFIGS = ["config/config.disruption_common.yaml", "config/config.fuel_disruption.yaml"]
# kind -> (shedding generator carrier, bus carrier or None, title, what is shed)
KINDS = {
    "electricity": ("load-shedding-electricity", None, "Electricity", "load shedding"),
    "district_heat": ("load-shedding-heat", "urban central heat",
                      "District heating (urban central heat)", "heat shedding"),
}
PANELS = ["peak_MW", "ens_GWh", "shedding_hours"]
GAP = 0.25   # width of the empty column between fuel groups (in case-column widths)
COLUMNS = ["variant", "weather_year", "case", "duration_hours", "event_start", "event_end",
           "path", "network_mtime", "kind", "ens_MWh", "peak_MW", "shedding_hours"]
REF_COLUMNS = ["path", "network_mtime", "kind", "peak_demand_MW", "demand_MWh", "year_hours"]


def shedding(n, region, noise):
    """-> {kind: (energy not served MWh, peak MW, hours with shedding)} of the region over
    every snapshot of the network. Hours at or below `noise` count as 0."""
    gens = n.generators
    bus_carrier = gens.bus.map(n.buses.carrier)
    in_region = gens.bus.map(n.buses.location).eq(region) | gens.bus.eq(region)
    w = n.snapshot_weightings.generators
    out = {}
    for kind, (carrier, on_bus, _, _) in KINDS.items():
        mask = in_region & gens.carrier.eq(carrier)
        if on_bus is not None:
            mask &= bus_carrier.eq(on_bus)
        shed = (n.generators_t.p.reindex(columns=gens.index[mask], fill_value=0.0)
                .fillna(0.0).clip(lower=0).sum(axis=1))
        shed = shed.where(shed > noise, 0.0)
        out[kind] = (float((shed * w.reindex(shed.index).fillna(1.0)).sum()),
                     float(shed.max()) if len(shed) else 0.0, int((shed > noise).sum()))
    return out


def collect(cfg, region, noise, cache_csv):
    """-> one row per solved (variant, weather year, case, duration, kind); the baseline
    is repeated for every duration (one network, read once)."""
    cache = {}
    if cache_csv.exists():
        old = pd.read_csv(cache_csv, dtype={"variant": str, "weather_year": str,
                                            "network_mtime": "int64"})
        for r in old.itertuples():
            cache.setdefault((r.path, r.network_mtime), {})[r.kind] = (
                r.ens_MWh, r.peak_MW, int(r.shedding_hours))
    rows, loaded = [], {}
    for cell in event_cells(cfg):
        for case, path in cell["paths"].items():
            if not path.exists():
                continue
            key = (str(path), path.stat().st_mtime_ns)
            if key not in loaded:
                if key in cache and set(cache[key]) == set(KINDS):
                    loaded[key] = cache[key]
                else:
                    print(f"loading {path}")
                    gc.collect()
                    n = pypsa.Network(path)
                    try:
                        loaded[key] = shedding(n, region, noise)
                    finally:
                        del n
                        gc.collect()
            for kind, (ens, peak, hours) in loaded[key].items():
                rows.append({"variant": cell["variant"], "weather_year": cell["year"],
                             "case": case, "duration_hours": cell["hours"],
                             "event_start": cell["start"], "event_end": cell["end"],
                             "path": key[0], "network_mtime": key[1], "kind": kind,
                             "ens_MWh": ens, "peak_MW": peak, "shedding_hours": hours})
    return pd.DataFrame(rows, columns=COLUMNS)


def heat_demand(n, region):
    """Hourly district heat demand (MW): Loads on the region's urban central heat bus."""
    buses = n.buses.index[(n.buses.location == region)
                          & n.buses.carrier.eq("urban central heat")]
    loads = n.loads.index[n.loads.bus.isin(buses)]
    return n.get_switchable_as_dense("Load", "p_set")[loads].sum(axis=1)


def references(t, reference, region, noise, cache_csv):
    """-> {(variant, kind): (peak reference MW, annual demand MWh, year hours, weather
    year)} from each variant's no-disruption network of the reference weather year (any
    solved year if that one is missing)."""
    cache = {}
    if cache_csv.exists():
        old = pd.read_csv(cache_csv, dtype={"network_mtime": "int64"})
        if set(REF_COLUMNS) <= set(old.columns):   # else an older cache: read again
            cache = {(r.path, r.network_mtime, r.kind): r for r in old.itertuples()}
    out, rows = {}, []
    for variant, g in t[(t.case == BASE) & (t.kind == "electricity")].groupby("variant",
                                                                             sort=False):
        pick = g[g.weather_year == reference]
        r = (pick if len(pick) else g).iloc[0]
        key = (r.path, int(r.network_mtime))
        if all(key + (k,) in cache for k in KINDS):
            vals = {k: (cache[key + (k,)].peak_demand_MW, cache[key + (k,)].demand_MWh,
                        cache[key + (k,)].year_hours) for k in KINDS}
        else:
            print(f"reference values from {r.path}")
            n = pypsa.Network(r.path)
            w = n.snapshot_weightings.generators
            power = missing_demand(region_balance(n, region, "power", noise)).demand_MW
            heat = heat_demand(n, region)
            vals = {"electricity": (float(power.max()) if len(power) else 0.0,
                                    float((power * w.reindex(power.index).fillna(1.0)).sum()),
                                    float(w.sum())),
                    "district_heat": (float(heat.max()) if len(heat) else 0.0,
                                      float((heat * w.reindex(heat.index).fillna(1.0)).sum()),
                                      float(w.sum()))}
            del n, w, power, heat
            gc.collect()
        for k, v in vals.items():
            out[(variant, k)] = v + (r.weather_year,)
            rows.append(dict(zip(REF_COLUMNS, key + (k,) + v)))
    pd.DataFrame(rows, columns=REF_COLUMNS).to_csv(cache_csv, index=False)
    return out


def panel_labels(kind, log=True):
    what = KINDS[kind][3]
    scale = " (symlog)" if log else ""
    return {"peak_MW": f"peak {what}\n(MW)",
            "ens_GWh": "energy not served\n(GWh" + (", symlog)" if log else ")"),
            "shedding_hours": f"hours with\n{what}{scale}"}


def pct_label(v, _=None):
    """Tick label in %, keeping the decimals a tick needs: 1.25 % stays 1.25 % (rounding
    to whole numbers printed 1.25 and 1.5 as '1 %' and '2 %')."""
    if v == 0:
        return "0 %"
    if abs(v) < 1:
        return f"{v:.2g} %"
    return f"{v:,.2f}".rstrip("0").rstrip(".") + " %"


def add_share_axes(axes, ref, kind, label, log=True):
    """Right-hand % axis on the last column of each row (a twin axis with the same scale
    times a constant, also symlog), as plot_duration_spread.add_share_axes."""
    peak_ref, demand, year_h, year = ref
    if kind == "electricity":
        peak_text = (f"% of {label} peak total\nelectricity demand\n"
                     f"(100 % = {peak_ref:,.0f} MW, {year})")
        demand_text = (f"% of {label} annual electricity demand\n"
                       f"(100 % = {demand / 1e6:,.1f} TWh, {year})")
    else:
        peak_text = (f"% of {label} peak district heat demand\n"
                     f"(100 % = {peak_ref:,.0f} MW, {year})")
        demand_text = (f"% of {label} annual district heat demand\n"
                       f"(100 % = {demand / 1e6:,.1f} TWh, {year})")
    factors = {"peak_MW": (100 / peak_ref if peak_ref > 0 else None, peak_text),
               "ens_GWh": (100 / (demand / 1e3) if demand > 0 else None, demand_text),
               "shedding_hours": (100 / year_h if year_h > 0 else None,
                                  f"% of the year\n(100 % = {year_h:,.0f} h)")}
    for i, col in enumerate(PANELS):
        k, text = factors[col]
        if k is None:
            continue
        ax = axes[i][-1]
        tw = ax.twinx()
        if log and col in LINTHRESH:
            tw.set_yscale("symlog", linthresh=LINTHRESH[col] * k, linscale=0.5)
        lo, hi = ax.get_ylim()
        tw.set_ylim(lo * k, hi * k)
        tw.yaxis.set_major_formatter(plt.FuncFormatter(pct_label))
        tw.tick_params(labelsize=8)
        tw.set_ylabel(text, fontsize=8)
        tw.spines["top"].set_visible(False)


def layout(cases, gaps=True):
    """-> (list of column slots: case name or None for a gap, width ratios). The baseline
    is narrow, a gap goes between fuel groups."""
    slots, widths, last = [], [], None
    for c in cases:
        fuel = None if c == BASE else c.split("_")[0]
        if gaps and last is not None and fuel != last and c != BASE:
            slots.append(None)
            widths.append(GAP)
        slots.append(c)
        widths.append(0.4 if c == BASE else 1.0)
        last = fuel
    return slots, widths


def plot_kind(t, kind, years, cases, durations, labels, title, share_ref=None, label="DK2",
              col_width=2.0, gaps=True, log=True):
    """t: rows of one variant and kind. years: reference first. cases: BASE first.
    log=False: linear y-axes on every row (no symlog)."""
    colors = {y: YEAR_COLORS[i % len(YEAR_COLORS)] for i, y in enumerate(years)}
    order = sorted(years)
    offset = {y: (order.index(y) - (len(years) - 1) / 2) * 0.09 for y in years}
    xs = {h: i for i, h in enumerate(durations)}
    slots, widths = layout(cases, gaps)
    panels = PANELS + ([PRICE] if PRICE in t else [])
    fig, grid = plt.subplots(len(panels), len(slots),
                             figsize=(col_width * sum(widths) + 2.6, 2.7 * len(panels) + 0.1),
                             sharey="row", squeeze=False, constrained_layout=True,
                             gridspec_kw={"width_ratios": widths})
    for j, slot in enumerate(slots):
        if slot is None:
            for i in range(len(panels)):
                grid[i, j].set_visible(False)
    used = [j for j, s in enumerate(slots) if s is not None]
    axes = grid[:, used]   # the case columns only
    ylabels = {**panel_labels(kind, log), PRICE: panel_label(kind, "fuel cut")}
    t = t.assign(ens_GWh=t.ens_MWh / 1e3)
    for j, case in enumerate(cases):
        sub = t[t.case == case]
        if case == BASE:   # one network per weather year: a single x position
            sub = sub.drop_duplicates(["weather_year"]).assign(duration_hours=durations[0])
            pos = {durations[0]: 0}
        else:
            pos = xs
        for i, col in enumerate(panels):
            ax = axes[i, j]
            no_dots = col == PRICE and case == BASE   # the change is 0 by definition
            if col == PRICE:
                ax.axhline(0, color="#1a1a1a", lw=0.8, zorder=2)
            if no_dots:
                write_base_prices(ax, t[t.case == BASE], short_label)
            for h, g in sub.groupby("duration_hours"):
                if len(g) > 1 and not no_dots:   # min-max bar behind the dots
                    ax.plot([pos[h], pos[h]], [g[col].min(), g[col].max()], color="#d9d9d9",
                            lw=9, solid_capstyle="butt", zorder=1)
            for year in years:
                g = sub[sub.weather_year == year]
                if g.empty or no_dots:
                    continue
                ax.scatter([pos[h] + offset[year] for h in g.duration_hours], g[col],
                           s=26, color=colors[year], zorder=3, clip_on=False,
                           edgecolor="white", lw=0.7)
            if log and col in LINTHRESH:
                ax.set_yscale("symlog", linthresh=LINTHRESH[col], linscale=0.5)
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"
                                                           if v >= 1 or v == 0 else f"{v:g}"))
            ax.grid(axis="y", color="#e6e6e6", lw=0.6)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            last_row = i == len(panels) - 1
            if case == BASE:
                ax.set_xlim(-0.6, 0.6)
                ax.set_xticks([0], ["no\nfuel cut"] if last_row else [""])
            else:
                ax.set_xlim(-0.5, len(durations) - 0.5)
                ax.set_xticks(range(len(durations)),
                              [short_label(h) for h in durations] if last_row
                              else [""] * len(durations), fontsize=8)
            if j == 0:
                ax.set_ylabel(ylabels[col], fontsize=9)
        n_years = sub.weather_year.nunique()
        name = "no fuel cut\n(reference)" if case == BASE else case_label(case, labels)
        axes[0, j].set_title(f"{name}\n[{n_years}/{len(years)} years]", fontsize=9)
    for i, col in enumerate(PANELS):   # shared row limits from all panels' data
        top = float(t[col].max()) if len(t) else 0.0
        top = (top * 2.0 if log and col in LINTHRESH else top * 1.08) if top > 0 else 1.0
        axes[i, 0].set_ylim(0, max(top, 1.0))
    if PRICE in t:
        axes[-1, 0].set_ylim(price_limits(t, 0.08))
    if share_ref is not None:
        add_share_axes(axes, share_ref, kind, label, log)
    handles, names = [], []
    for k, y in enumerate(years):
        solved = (t.weather_year == y).any()
        handles.append(plt.Line2D([], [], marker="o", ls="", ms=6, color=colors[y],
                                  mec="white", alpha=1.0 if solved else 0.35))
        names.append(y + (" (reference)" if k == 0 else "") + ("" if solved else " (not solved)"))
    handles.append(plt.Line2D([], [], color="#d9d9d9", lw=6))
    names.append("min-max over weather years")
    fig.legend(handles, names, loc="outside lower center", ncol=min(len(names), 8),
               frameon=False, fontsize=8.5, title="weather year", title_fontsize=9)
    fig.suptitle(title, fontsize=10.5)
    return fig


def main(*config_paths):
    cfg = load_config(config_paths or CONFIGS)["disruption"]
    if cfg["campaign"] != "fuel":
        raise ValueError("Load config.fuel_disruption.yaml after the common config.")
    opts = cfg.get("plotting", {})
    region, label = opts.get("region", "DK0 0AC"), opts.get("region_label", "DK2")
    noise = float(opts.get("shed_noise_mw", 0.1))
    labels = opts.get("case_labels") or {}
    focus_pct = int((opts.get("fuel_duration_spread") or {}).get("focus_pct", 100))
    years = ordered_years(cfg)
    fig_dir = Path(cfg["output_root"]) / cfg["campaign"] / "plots" / "duration_spread"
    fig_dir.mkdir(parents=True, exist_ok=True)
    csv = fig_dir / f"fuel_duration_spread_{label}.csv"

    t = collect(cfg, region, noise, csv)
    if t.empty:
        print("nothing solved yet")
        return
    t.to_csv(csv, index=False)
    refs = references(t, years[0], region, noise,
                      fig_dir / f"fuel_duration_spread_{label}_references.csv")
    prices = collect_prices(t, region, fig_dir / f"duration_prices_{label}.csv")
    t = add_prices(t, prices)
    t.to_csv(fig_dir / f"fuel_duration_spread_{label}_price_changes.csv", index=False)
    for (variant, kind), g in t.groupby(["variant", "kind"], sort=False):
        stems = list(dict.fromkeys(c for c in g.case if c != BASE))
        durations = sorted(int(h) for h in g.duration_hours.unique())
        title = (f"{KINDS[kind][2]} in {label}: {KINDS[kind][3]} over the whole year, by "
                 f"fuel-cut duration and weather year: {variant}")
        focus = [c for c in stems if c.endswith(f"_{focus_pct}pct")]
        figures = [([BASE] + stems, "", 2.0, True)]
        if focus:
            figures.append(([BASE] + focus, f"_{focus_pct}pct", 3.6, False))
        for (cases, suffix, width, gaps), log in [(f, lg) for f in figures
                                                   for lg in (True, False)]:
            fig = plot_kind(g, kind, years, cases, durations, labels, title,
                            share_ref=refs.get((variant, kind)), label=label, col_width=width,
                            gaps=gaps, log=log)
            png = fig_dir / (f"fuel_duration_spread_{label}_{kind}_{variant}{suffix}"
                             f"{'' if log else '_linear'}.png")
            fig.savefig(png, dpi=200, bbox_inches="tight")
            plt.close(fig)
            del fig
            gc.collect()
            print(f"wrote {png}")


if __name__ == "__main__":
    main(*sys.argv[1:])
