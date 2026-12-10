# SPDX-License-Identifier: MIT
"""Spread of load shedding across weather years AND outage durations, per disruption case.

The duration version of plot_disruption_spread.py. Standalone (not part of the Snakemake
workflow). One figure per network variant, a grid of panels:
  rows    = peak load shedding (MW), energy not served (GWh) and hours with load shedding;
            the last two on symlog axes (1 hour to 90 day outages span orders of magnitude,
            and 0 stays visible)
  columns = the no-outage baseline (reference), then each case (SE, DE, DK1, pairs, all)
  x-axis  = outage duration (1 hour, 1 day, 1 week, 30 days, 90 days)
  marks   = one dot per weather year (reference year black, same size), grey min-max bar
            per duration

Electricity only, region = plotting.region (default DK2 = DK0 0AC), WHOLE simulated year
(also shedding outside the event), absolute values, hourly shedding at or below
plotting.shed_noise_mw counts as 0: the same numbers as plot_shedding_table.py.
Each weather year picks its own event windows (event_windows.csv), so one duration is a
different date in each year, and a longer outage can occasionally shed less than a
shorter one (different window); the plot shows that as it is.

Bottom panel (linear in every figure, can go below 0): change in the average DK2 electricity price
over the OUTAGE HOURS, one dot per weather year, against no outage in the same weather year
and hours; see duration_prices.py. The no-outage column lists the no-outage price per
duration (lowest-highest weather year).

Right-hand axes (last column) show the same values relative to one fixed number per
variant, read from its no-outage network of the reference weather year:
  peak             % of DK2 peak total electricity demand: the highest hour of the year,
                   everything used in DK2 (fixed demand, heat pumps and resistive heaters, EV
                   charging net of V2G, hydrogen, grid losses), no exports or battery charging
  energy           % of DK2 annual electricity demand (reference year, no outage)
  hours            % of the year
A second figure per variant shows only the reference and plotting.duration_spread.
focus_case (default se_de_dk1 = all three cables out), with wider columns. Every figure
is also written with linear y-axes (suffix _linear), easier to read off than symlog.

Metrics are cached in the CSV below; a network is only reloaded when it is new or its file
changed. Run from the repository root, config files merged in order (common file first)::

    pixi run python scripts/plot_duration_spread.py config/config.disruption_common.yaml config/config.interconnector_disruption.yaml

Output: {output_root}/{campaign}/plots/duration_spread/
    duration_spread_<label>_<variant>.png
    duration_spread_<label>_<variant>_<focus_case>.png     reference + focus case only
    ..._linear.png                       the same two figures with linear y-axes
    duration_spread_<label>.csv     one row per variant, weather year, case and duration
    duration_spread_<label>_price_changes.csv  prices and changes (EUR/MWh, %) per run
    duration_prices_<label>.csv                average prices (cache)
    duration_spread_<label>_references.csv     the 100 % values of the right-hand axes
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pypsa

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.disruption_plot_helpers import YEAR_COLORS, load_config  # noqa: E402
from scripts.disruption_plot_helpers import BASE, CONFIGS, case_label, event_cells  # noqa: E402
from scripts.duration_prices import (  # noqa: E402
    PRICE, add_prices, collect_prices, panel_label, price_limits, write_base_prices,
)
from scripts.outage_helpers import missing_demand, region_balance  # noqa: E402
from scripts.plot_shedding_table import shedding  # noqa: E402
from scripts.plot_spare_capacity import FIRM_ORDER, NOT_PRODUCERS, group  # noqa: E402

FIRM_GROUPS = FIRM_ORDER + ["Battery"]   # V2G left out: depends on driving and plug-in
DEFAULT_FOCUS = "se_de_dk1"              # second figure: reference + this case only
REF_COLUMNS = ["path", "network_mtime", "firm_MW", "demand_MWh", "year_hours", "peak_demand_MW"]
PANELS = [("peak_MW", "peak load shedding\n(MW)"),
          ("ens_GWh", "energy not served\n(GWh, symlog)"),
          ("shedding_hours", "hours with\nload shedding (symlog)")]
SHORT = {1: "1 h", 24: "1 d", 168: "1 w", 720: "30 d", 2160: "90 d"}
LINTHRESH = {"ens_GWh": 0.1, "shedding_hours": 1.0}   # linear below, logarithmic above
COLUMNS = ["variant", "weather_year", "case", "duration_hours", "event_start", "event_end",
           "path", "network_mtime", "ens_MWh", "peak_MW", "shedding_hours"]


def short_label(hours):
    return SHORT.get(hours, f"{hours} h")


def collect(cfg, region, noise, cache_csv):
    """-> one row per solved (variant, weather year, case, duration); the baseline row is
    repeated for every duration (one network, read once)."""
    cache = {}
    if cache_csv.exists():
        old = pd.read_csv(cache_csv, dtype={"variant": str, "weather_year": str,
                                            "network_mtime": "int64"})
        cache = {(r.path, r.network_mtime): r for r in old.itertuples()}
    rows, loaded = [], {}
    for cell in event_cells(cfg):
        for case, path in cell["paths"].items():
            if not path.exists():
                continue
            key = (str(path), path.stat().st_mtime_ns)   # integer: exact after a CSV round trip
            if key in loaded:
                ens, peak, hours = loaded[key]
            elif key in cache:
                r = cache[key]
                ens, peak, hours = r.ens_MWh, r.peak_MW, int(r.shedding_hours)
            else:
                print(f"loading {path}")
                ens, peak, hours = shedding(pypsa.Network(path), region, noise)
            loaded[key] = (ens, peak, hours)
            rows.append({"variant": cell["variant"], "weather_year": cell["year"], "case": case,
                         "duration_hours": cell["hours"], "event_start": cell["start"],
                         "event_end": cell["end"], "path": key[0], "network_mtime": key[1],
                         "ens_MWh": ens, "peak_MW": peak, "shedding_hours": hours})
    return pd.DataFrame(rows, columns=COLUMNS)


def firm_capacity(n, region):
    """-> rated electricity output (MW) of the region's firm sources, the same groups as
    the firm part of plot_spare_capacity.py: thermal plants and CHPs, hydro, hydrogen,
    batteries. Not counted: wind, solar, interconnectors, V2G. Prints the breakdown."""
    buses = n.buses.index[(n.buses.location == region)
                          & n.buses.carrier.isin(["AC", "low voltage"])]
    parts = {}

    def add(carrier, mw):
        g = group(carrier)
        if g in FIRM_GROUPS and mw > 0:
            parts[g] = parts.get(g, 0.0) + float(mw)

    gens = n.generators[n.generators.bus.isin(buses)
                        & ~n.generators.carrier.str.contains("load-shedding")]
    for r in gens.itertuples():
        add(r.carrier, r.p_nom_opt)
    for r in n.storage_units[n.storage_units.bus.isin(buses)].itertuples():
        add(r.carrier, r.p_nom_opt)
    L = n.links
    into = L[L.bus1.isin(buses) & ~L.bus0.isin(buses) & ~L.carrier.str.contains(NOT_PRODUCERS)]
    for r in into.itertuples():
        add(r.carrier, r.p_nom_opt * r.efficiency)   # output side
    print("  firm capacity (MW): " + ", ".join(f"{g} {v:,.0f}" for g, v in parts.items()))
    return sum(parts.values())


def references(t, reference, region, noise, cache_csv):
    """-> {variant: (firm MW, annual electricity demand MWh, hours in the year, peak total
    electricity demand MW, weather year)} from each
    variant's no-outage network of the reference weather year (any solved year if that one
    is missing): the 100 % of the secondary y-axes. Cached like the metrics."""
    cache = {}
    if cache_csv.exists():
        old = pd.read_csv(cache_csv, dtype={"network_mtime": "int64"})
        if set(REF_COLUMNS) <= set(old.columns):   # else an older cache: read again
            cache = {(r.path, r.network_mtime): r for r in old.itertuples()}
    out, rows = {}, []
    for variant, g in t[t.case == BASE].groupby("variant", sort=False):
        pick = g[g.weather_year == reference]
        r = (pick if len(pick) else g).iloc[0]
        key = (r.path, int(r.network_mtime))
        if key in cache:
            c = cache[key]
            vals = (c.firm_MW, c.demand_MWh, c.year_hours, c.peak_demand_MW)
        else:
            print(f"reference values from {r.path}")
            n = pypsa.Network(r.path)
            demand = missing_demand(region_balance(n, region, "power", noise)).demand_MW
            w = n.snapshot_weightings.generators.reindex(demand.index).fillna(1.0)
            vals = (firm_capacity(n, region), float((demand * w).sum()), float(w.sum()),
                    float(demand.max()))
        out[variant] = vals + (r.weather_year,)
        rows.append(dict(zip(REF_COLUMNS, key + vals)))
    pd.DataFrame(rows, columns=REF_COLUMNS).to_csv(cache_csv, index=False)
    return out


def pct_label(v, _=None):
    """Tick label in %, keeping the decimals a tick needs: 1.25 % stays 1.25 % (rounding
    to whole numbers printed 1.25 and 1.5 as '1 %' and '2 %')."""
    if v == 0:
        return "0 %"
    if abs(v) < 1:
        return f"{v:.2g} %"
    return f"{v:,.2f}".rstrip("0").rstrip(".") + " %"


def add_share_axes(axes, ref, label, log=True):
    """Right-hand % axis on the last column of each row. ref = references(): (firm MW,
    demand MWh, year hours, peak demand MW, weather year). A twin axis with the same scale times a constant (also symlog:
    the linear threshold is scaled too), so its ticks sit exactly on the left values."""
    _, demand, year_h, peak, year = ref
    factors = {"peak_MW": (100 / peak if peak > 0 else None,
                           f"% of {label} peak total\nelectricity demand\n"
                           f"(100 % = {peak:,.0f} MW, {year})"),
               "ens_GWh": (100 / (demand / 1e3) if demand > 0 else None,
                           f"% of {label} annual electricity demand\n"
                           f"(100 % = {demand / 1e6:,.1f} TWh, {year})"),
               "shedding_hours": (100 / year_h if year_h > 0 else None,
                                  f"% of the year\n(100 % = {year_h:,.0f} h)")}
    for i, (col, _) in enumerate(PANELS):
        k, text = factors[col]
        if k is None:
            continue
        ax = axes[i, -1]
        tw = ax.twinx()
        if log and col in LINTHRESH:
            tw.set_yscale("symlog", linthresh=LINTHRESH[col] * k, linscale=0.5)
        lo, hi = ax.get_ylim()
        tw.set_ylim(lo * k, hi * k)
        tw.yaxis.set_major_formatter(plt.FuncFormatter(pct_label))
        tw.tick_params(labelsize=8)
        tw.set_ylabel(text, fontsize=8)
        tw.spines["top"].set_visible(False)


def plot_variant(t, years, cases, durations, labels, title, share_ref=None, label="DK2",
                 col_width=2.15, log=True):
    """t: rows of one variant. years: reference first. cases: BASE first.
    share_ref: reference values for the right-hand % axes (see add_share_axes), None = none.
    log=False: linear y-axes on every row (no symlog)."""
    colors = {y: YEAR_COLORS[i % len(YEAR_COLORS)] for i, y in enumerate(years)}
    order = sorted(years)
    offset = {y: (order.index(y) - (len(years) - 1) / 2) * 0.09 for y in years}
    xs = {h: i for i, h in enumerate(durations)}
    widths = [0.4 if c == BASE else 1.0 for c in cases]
    panels = PANELS + ([(PRICE, panel_label("electricity"))] if PRICE in t else [])
    fig, axes = plt.subplots(len(panels), len(cases),
                             figsize=(col_width * sum(widths) + 2.3, 2.7 * len(panels) + 0.1),
                             sharey="row", squeeze=False, constrained_layout=True,
                             gridspec_kw={"width_ratios": widths})
    t = t.assign(ens_GWh=t.ens_MWh / 1e3)
    for j, case in enumerate(cases):
        sub = t[t.case == case]
        if case == BASE:   # one network per weather year: a single x position
            sub = sub.drop_duplicates(["weather_year"]).assign(duration_hours=durations[0])
            pos = {durations[0]: 0}
        else:
            pos = xs
        for i, (col, ylabel) in enumerate(panels):
            ax = axes[i, j]
            no_dots = col == PRICE and case == BASE   # the change is 0 by definition
            if col == PRICE:
                ax.axhline(0, color="#1a1a1a", lw=0.8, zorder=2)
            if no_dots:
                write_base_prices(ax, t[t.case == BASE], short_label)
            for h, g in sub.groupby("duration_hours"):
                x = pos[h]
                if len(g) > 1 and not no_dots:   # min-max bar behind the dots
                    ax.plot([x, x], [g[col].min(), g[col].max()], color="#d9d9d9", lw=9,
                            solid_capstyle="butt", zorder=1)
            for k, year in enumerate(years):
                g = sub[sub.weather_year == year]
                if g.empty or no_dots:
                    continue
                ref = k == 0
                ax.scatter([pos[h] + offset[year] for h in g.duration_hours], g[col],
                           s=26, color=colors[year], zorder=3, clip_on=False,
                           edgecolor="white", lw=0.7,
                           label=f"{year} (reference)" if ref else year)
            if log and col in LINTHRESH:
                ax.set_yscale("symlog", linthresh=LINTHRESH[col], linscale=0.5)
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"
                                                           if v >= 1 or v == 0 else f"{v:g}"))
            ax.grid(axis="y", color="#e6e6e6", lw=0.6)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if case == BASE:
                ax.set_xlim(-0.6, 0.6)
                ax.set_xticks([0], ["no\noutage"] if i == len(panels) - 1 else [""])
            else:
                ax.set_xlim(-0.5, len(durations) - 0.5)
                ax.set_xticks(range(len(durations)),
                              [short_label(h) for h in durations] if i == len(panels) - 1
                              else [""] * len(durations), fontsize=8)
            if j == 0:
                ax.set_ylabel(ylabel if log else ylabel.replace(", symlog", "")
                              .replace(" (symlog)", ""), fontsize=9)
        if j == len(cases) - 1:   # shared row limits from all panels' data, set once
            for i, (col, _) in enumerate(PANELS):
                top = float(t[col].max()) if len(t) else 0.0
                top = (top * 2.0 if log and col in LINTHRESH else top * 1.08) if top > 0 else 1.0
                axes[i, 0].set_ylim(0, max(top, 1.0))
            if PRICE in t:
                axes[-1, 0].set_ylim(price_limits(t, 0.08))
        n_years = sub.weather_year.nunique()
        name = "no outage\n(reference)" if case == BASE else case_label(case, labels)
        axes[0, j].set_title(f"{name}\n[{n_years}/{len(years)} years]", fontsize=9)
    if share_ref is not None:
        add_share_axes(axes, share_ref, label, log)
    handles, names = [], []
    for k, y in enumerate(years):
        solved = (t.weather_year == y).any()
        handles.append(plt.Line2D([], [], marker="o", ls="", ms=6,
                                  color=colors[y], mec="white",
                                  alpha=1.0 if solved else 0.35))
        names.append(y + (" (reference)" if k == 0 else "") + ("" if solved else " (not solved)"))
    handles.append(plt.Line2D([], [], color="#d9d9d9", lw=6))
    names.append("min-max over weather years")
    fig.legend(handles, names, loc="outside lower center",
               ncol=min(len(names), 8 if len(cases) > 3 else 3),
               frameon=False, fontsize=8.5, title="weather year", title_fontsize=9)
    fig.suptitle(title, fontsize=10.5)
    return fig


def main(*config_paths):
    cfg = load_config(config_paths or CONFIGS)["disruption"]
    opts = cfg.get("plotting", {})
    region, label = opts.get("region", "DK0 0AC"), opts.get("region_label", "DK2")
    noise = float(opts.get("shed_noise_mw", 0.1))
    labels = opts.get("case_labels") or {}
    reference = cfg.get("default_weather_year")
    years = list(cfg["weather_years"])
    years = [reference] + [y for y in years if y != reference] if reference in years else years
    fig_dir = Path(cfg["output_root"]) / cfg["campaign"] / "plots" / "duration_spread"
    fig_dir.mkdir(parents=True, exist_ok=True)
    csv = fig_dir / f"duration_spread_{label}.csv"

    t = collect(cfg, region, noise, csv)
    if t.empty:
        print("nothing solved yet")
        return
    t.to_csv(csv, index=False)
    refs = references(t, reference, region, noise,
                      fig_dir / f"duration_spread_{label}_references.csv")
    prices = collect_prices(t, region, fig_dir / f"duration_prices_{label}.csv")
    t = add_prices(t, prices)
    t.to_csv(fig_dir / f"duration_spread_{label}_price_changes.csv", index=False)
    focus = str((opts.get("duration_spread") or {}).get("focus_case", DEFAULT_FOCUS))
    for variant, g in t.groupby("variant", sort=False):
        stems = list(dict.fromkeys(c for c in g.case if c != BASE))
        durations = sorted(int(h) for h in g.duration_hours.unique())
        title = (f"Electricity load shedding in {label} over the whole year, by outage "
                 f"duration and weather year: {variant}")
        figures = [([BASE] + stems, "", 2.15)]
        if focus in stems:   # second figure: reference vs the focus case only, wider columns
            figures.append(([BASE, focus], f"_{focus}", 4.0))
        for (cases, suffix, width), log in [(f, lg) for f in figures for lg in (True, False)]:
            fig = plot_variant(g, years, cases, durations, labels, title,
                               share_ref=refs.get(variant), label=label, col_width=width,
                               log=log)
            png = fig_dir / (f"duration_spread_{label}_{variant}{suffix}"
                             f"{'' if log else '_linear'}.png")
            fig.savefig(png, dpi=200, bbox_inches="tight")
            plt.close(fig)
            print(f"wrote {png}")


if __name__ == "__main__":
    main(*sys.argv[1:])
