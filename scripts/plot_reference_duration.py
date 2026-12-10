# SPDX-License-Identifier: MIT
"""Linear duration plots for ONLY network 2025 and weather 2013-2014.

One point per case/duration, with grey zero-to-value bars and right-hand percent
axes. Uses the existing whole-year shedding metrics and baseline denominators.
All configured cases/durations are displayed; missing runs are marked, never zero.
Fuel produces electricity and urban-central district-heat figures. Existing
multi-weather spread plots/caches are preserved.

Bottom panel: change in the average DK2 electricity price (fuel heat figure: urban
central heat price) in EUR/MWh, over the OUTAGE HOURS of that duration only, against the
no-outage run in the SAME hours; the % of that no-outage price is written at each dot.
The no-outage column lists the no-outage price per duration. Load-shedding prices are
replaced as in plot_generator_profit.py (normal_prices there): electricity by the cost of
the most expensive DK2 plant running, heat by the median normal price.

    python scripts/plot_reference_duration.py config/config.disruption_common.yaml config/config.interconnector_disruption.yaml
    python scripts/plot_reference_duration.py config/config.disruption_common.yaml config/config.fuel_disruption.yaml

Output: <output_root>/<campaign>/plots/reference_duration/ (PNG, SVG, CSV).
"""
from copy import deepcopy
import gc
from pathlib import Path
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pypsa

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.disruption_plot_helpers import (
    BASE, CONFIGS, case_label, load_config, shedding_price_threshold,
)
from scripts.disruption_scenarios import scenario_definitions
from scripts import plot_duration_spread as interconnector
from scripts import plot_fuel_duration_spread as fuel
from scripts.plot_generator_profit import normal_prices

VARIANT = "2025"
WEATHER = "2013-2014"
PANELS = ["peak_MW", "ens_GWh", "shedding_hours"]
PRICE = "price_change"   # bottom panel, drawn when the table has price columns
PRICE_NAMES = {"electricity": "electricity price", "district_heat": "urban central heat price"}
PRICE_KEY = ["path", "network_mtime", "event_start", "event_end"]
PRICE_COLS = PRICE_KEY + ["electricity", "district_heat", "electricity_hours_replaced",
                          "district_heat_hours_replaced"]


def average_prices(n, region, start, end):
    """-> average electricity and urban central heat price (EUR/MWh) of the region over
    [start, end), load-shedding prices replaced, and the number of replaced hours."""
    scarcity, _ = shedding_price_threshold(n)
    prices, scarce, replaced, _ = normal_prices(n, region, (start, end), scarcity)
    w = n.snapshot_weightings.generators.reindex(prices.index).fillna(1.0)
    heat = n.buses.index[(n.buses.location == region)
                         & n.buses.carrier.eq("urban central heat")]
    heat = [b for b in heat if b in prices]

    def mean(series):
        return float((series * w).sum() / w.sum()) if len(w) else float("nan")

    return {"electricity": mean(prices[region]),
            "district_heat": mean(prices[heat].mean(axis=1)) if heat else float("nan"),
            "electricity_hours_replaced": int(scarce.sum()),
            "district_heat_hours_replaced": int(replaced[heat].any(axis=1).sum())}


def collect_prices(table, region, cache_csv):
    """-> one row per (network, event window) of the table, columns PRICE_COLS. A network
    is only loaded when it is new or its file changed."""
    wanted = table[PRICE_KEY].drop_duplicates().copy()
    for c in ("event_start", "event_end"):
        wanted[c] = wanted[c].map(lambda t: str(pd.Timestamp(t)))
    cache = {}
    if cache_csv.exists():
        old = pd.read_csv(cache_csv, dtype={"network_mtime": "int64"})
        if set(PRICE_COLS) <= set(old.columns):
            cache = {tuple(r[:len(PRICE_KEY)]): r
                     for r in old[PRICE_COLS].itertuples(index=False, name=None)}
    rows = []
    for path, windows in wanted.groupby("path", sort=False):
        n = None
        for key in windows.itertuples(index=False, name=None):
            if key in cache:
                rows.append(cache[key])
                continue
            if n is None:
                print(f"prices from {path}")
                n = pypsa.Network(path)
            values = average_prices(n, region, pd.Timestamp(key[2]), pd.Timestamp(key[3]))
            rows.append(key + tuple(values[c] for c in PRICE_COLS[len(PRICE_KEY):]))
        del n
        gc.collect()
    out = pd.DataFrame(rows, columns=PRICE_COLS)
    out.to_csv(cache_csv, index=False)
    return out


def add_prices(table, prices):
    """-> table plus, per row (its own kind; electricity when there is no kind column):
    price, base_price (no outage, same hours), price_change (EUR/MWh), price_change_pct."""
    out = table.copy()
    for c in ("event_start", "event_end"):
        out[c] = out[c].map(lambda t: str(pd.Timestamp(t)))
    found = prices.set_index(PRICE_KEY)
    kinds = out.kind if "kind" in out else pd.Series("electricity", index=out.index)
    keys = list(out[PRICE_KEY].itertuples(index=False, name=None))
    out["price"] = [found.at[k, kind] for k, kind in zip(keys, kinds)]
    out["price_hours_replaced"] = [found.at[k, f"{kind}_hours_replaced"]
                                   for k, kind in zip(keys, kinds)]
    base = {(kind, h): p for kind, h, p, case in
            zip(kinds, out.duration_hours, out.price, out.case) if case == BASE}
    out["base_price"] = [base.get((kind, h), float("nan"))
                         for kind, h in zip(kinds, out.duration_hours)]
    out[PRICE] = out.price - out.base_price
    out["price_change_pct"] = (100 * out[PRICE] / out.base_price).where(out.base_price > 0)
    return out


def value_label(value, _=None):
    # Preserve fractional GWh/MW and distinct linear ticks (e.g. 1.0 vs 1.2).
    return (f"{value:,.3f}".rstrip("0").rstrip(".")
            if abs(value) >= .001 or value == 0 else f"{value:.2g}")


def bar_label(value, signed=False):
    """Value on top of a bar: whole numbers from 10 up, one decimal from 1 to 10, two
    below 1; trailing zeros dropped. Anything that would round to 0 shows as <0.01."""
    size = abs(value)
    if value and size < .005:
        return "<0.01" if value > 0 else ">-0.01"
    decimals = 0 if size >= 9.95 else 1 if size >= .995 else 2
    text = f"{value:{'+' if signed and value else ''},.{decimals}f}"
    return text.rstrip("0").rstrip(".") if decimals else text


def reference_config(config):
    """Restrict BEFORE collecting metrics so no other network/weather is loaded."""
    cfg = deepcopy(config)
    variants = {str(k): v for k, v in cfg["variants"].items()}
    if VARIANT not in variants or WEATHER not in cfg["weather_years"]:
        raise ValueError(f"Reference duration plots require {VARIANT} and {WEATHER}")
    cfg["variants"] = {VARIANT: variants[VARIANT]}
    cfg["weather_years"] = {WEATHER: cfg["weather_years"][WEATHER]}
    cfg["default_variant"], cfg["default_weather_year"] = VARIANT, WEATHER
    return cfg


def plot_reference(table, kind, cases, durations, labels, title, share_ref, label="DK2", fuel_campaign=False):
    """Match the original spread style, with one value and a zero-to-value bar. With
    price columns (add_prices) a fourth panel shows the price change."""
    keys = ["case", "duration_hours"]
    if table.duplicated(keys).any():
        raise ValueError("Expected one reference-weather value per case and duration")
    data = table.assign(ens_GWh=table.ens_MWh / 1000)
    slots, widths = (fuel.layout(cases) if fuel_campaign else
                    (cases, [.4 if c == BASE else 1. for c in cases]))
    panels = PANELS + ([PRICE] if PRICE in data else [])
    fig, grid = plt.subplots(len(panels), len(slots),
                             figsize=(2.25 * sum(widths) + 2.6, 2.7 * len(panels) + .1),
                             sharey="row", squeeze=False, constrained_layout=True,
                             gridspec_kw={"width_ratios": widths})
    for j, slot in enumerate(slots):
        if slot is None:
            for ax in grid[:, j]:
                ax.set_visible(False)
    axes = grid[:, [j for j, slot in enumerate(slots) if slot is not None]]
    event = "fuel cut" if fuel_campaign else "outage"
    ylabels = {**fuel.panel_labels(kind, log=False),
               PRICE: f"change in average\n{PRICE_NAMES[kind]}\nduring the {event} (€/MWh)"}
    has_missing = False
    for j, case in enumerate(cases):
        sub = data.loc[data.case.eq(case)]
        base_rows = sub.sort_values("duration_hours")
        if case == BASE:
            # The same no-disruption network is repeated for each event window.
            sub = sub.iloc[:1]
            expected = [durations[0]]
            if not sub.empty:
                sub = sub.assign(duration_hours=durations[0])
        else:
            expected = durations
        positions = {h: x for x, h in enumerate(expected)}
        missing = [h for h in expected if h not in set(sub.duration_hours)]
        has_missing |= bool(missing)
        for i, metric in enumerate(panels):
            ax = axes[i, j]
            if metric == PRICE:
                ax.axhline(0, color="#1a1a1a", lw=.8, zorder=2)
                if case == BASE:   # the price each change is measured from
                    lines = [f"{interconnector.short_label(r.duration_hours)}: {r.price:,.0f}"
                             for r in base_rows.itertuples() if pd.notna(r.price)]
                    ax.text(.5, .97, "\n".join(["price", "(€/MWh)"] + lines), fontsize=7,
                            color="#444444", ha="center", va="top", transform=ax.transAxes,
                            zorder=4, bbox=dict(facecolor="white", edgecolor="none", pad=1))
            for row in sub.itertuples():
                x, value = positions[row.duration_hours], getattr(row, metric)
                if metric == PRICE and (case == BASE or pd.isna(value)):
                    continue
                ax.plot([x, x], [0, value], color="#d9d9d9", lw=9,
                        solid_capstyle="butt", zorder=1)
                ax.scatter([x], [value], s=26, color="#1a1a1a", edgecolor="white",
                           lw=.7, zorder=3, clip_on=False)
                text, up = bar_label(value), True
                if metric == PRICE:
                    text, up = bar_label(value, signed=True), value >= 0
                    if pd.notna(row.price_change_pct):
                        text += f"\n({row.price_change_pct:+,.0f}%)"
                ax.annotate(text, (x, value), xytext=(0, 6 if up else -6),
                            textcoords="offset points", ha="center",
                            va="bottom" if up else "top", fontsize=7, color="#444444")
            if missing and not (metric == PRICE and case == BASE):
                ax.scatter([positions[h] for h in missing], [.04] * len(missing),
                           marker="x", color="#a65f00", s=24, zorder=4,
                           transform=ax.get_xaxis_transform())
            ax.set_xlim((-.6, .6) if case == BASE else (-.5, len(durations) - .5))
            ax.set_xticks(range(len(expected)),
                          (["no\nfuel cut" if fuel_campaign else "no\noutage"] if case == BASE
                           else [interconnector.short_label(h) for h in durations])
                          if i == len(panels) - 1 else [""] * len(expected), fontsize=8)
            ax.yaxis.set_major_formatter(plt.FuncFormatter(value_label))
            ax.grid(axis="y", color="#e6e6e6", lw=.6)
            ax.set_axisbelow(True)
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)
            if j == 0:
                ax.set_ylabel(ylabels[metric], fontsize=9)
        name = ("no fuel cut\n(reference)" if fuel_campaign else "no outage\n(reference)") if case == BASE else case_label(case, labels)
        axes[0, j].set_title(name, fontsize=9)
    for i, metric in enumerate(PANELS):
        top = data[metric].max() if not data.empty else 0.
        axes[i, 0].set_ylim(0, max(1., top * 1.2))
    if PRICE in panels:   # can be negative; room for the two-line labels on both sides
        change = data.loc[data.case.ne(BASE), PRICE].dropna()
        low, high = min([0., *change]), max([0., *change])
        room = .3 * max(high - low, 1.)
        axes[-1, 0].set_ylim(low - room if low < 0 else 0, high + room)
    if fuel_campaign:
        fuel.add_share_axes(axes, share_ref, kind, label, log=False)
    else:
        interconnector.add_share_axes(axes, share_ref, label, log=False)
    handles = [plt.Line2D([], [], marker="o", ls="", color="#1a1a1a", mec="white", ms=6),
               plt.Line2D([], [], color="#d9d9d9", lw=6)]
    names = [f"{WEATHER} (reference)", "zero to value"]
    if has_missing:
        handles.append(plt.Line2D([], [], marker="x", ls="", color="#a65f00"))
        names.append("not solved")
    fig.legend(handles, names, loc="outside lower center", ncol=len(names),
               frameon=False, fontsize=8.5, title="weather year", title_fontsize=9)
    fig.suptitle(title, fontsize=10.5)
    return fig


def main(*config_paths):
    cfg = reference_config(load_config(config_paths or CONFIGS)["disruption"])
    campaign = cfg["campaign"]
    if campaign not in ("interconnector", "fuel"):
        raise ValueError("Load an interconnector or fuel campaign config after the common config")
    is_fuel = campaign == "fuel"
    module = fuel if is_fuel else interconnector
    opts = cfg.get("plotting", {})
    region, label = opts.get("region", "DK0 0AC"), opts.get("region_label", "DK2")
    noise = float(opts.get("shed_noise_mw", .1))
    directory = Path(cfg["output_root"]) / campaign / "plots" / "reference_duration"
    directory.mkdir(parents=True, exist_ok=True)
    prefix = "fuel_duration_spread" if is_fuel else "duration_spread"
    shared = directory.parent / "duration_spread"
    table = module.collect(cfg, region, noise, shared / f"{prefix}_{label}.csv")
    if table.empty:
        raise FileNotFoundError(f"No solved {campaign} runs for {VARIANT}, {WEATHER}")
    table = table.loc[table.variant.astype(str).eq(VARIANT) & table.weather_year.eq(WEATHER)].copy()
    durations = sorted({int(h) for h in cfg["durations_hours"]})
    definitions = scenario_definitions(cfg)
    cases = [BASE] + list(dict.fromkeys(
        name.removesuffix(f"_{definition['duration_hours']}h") for name, definition in definitions.items()))
    table = table.loc[table.case.isin(cases) & table.duration_hours.isin(durations)]
    if table.loc[table.case.eq(BASE)].empty:
        raise FileNotFoundError(f"No solved {VARIANT}, {WEATHER} baseline for percent axes")
    # Seed a separate denominator cache; references() writes its selected subset.
    # Never overwrite the multi-network/multi-weather caches with filtered rows.
    refs_csv = directory / f"reference_duration_{label}_{VARIANT}_{WEATHER}_references.csv"
    source = shared / f"{prefix}_{label}_references.csv"
    if not refs_csv.exists() and source.exists():
        shutil.copyfile(source, refs_csv)
    refs = module.references(table, WEATHER, region, noise, refs_csv)
    prices = collect_prices(
        table, region, directory / f"reference_duration_{label}_{VARIANT}_{WEATHER}_prices.csv")
    table = add_prices(table, prices)
    table.to_csv(directory / f"reference_duration_{label}_{VARIANT}_{WEATHER}.csv", index=False)
    for kind in (fuel.KINDS if is_fuel else ["electricity"]):
        data = table.loc[table.kind.eq(kind)] if is_fuel else table
        reference = refs.get((VARIANT, kind) if is_fuel else VARIANT)
        if reference is None or any(v <= 0 for v in reference[:3]):
            raise ValueError(f"Missing or non-positive {kind} baseline denominators")
        title = (f"{fuel.KINDS[kind][2]} in {label}: {fuel.KINDS[kind][3]} over the whole year, "
                 f"by {'fuel-cut' if is_fuel else 'outage'} duration: {VARIANT}, {WEATHER}")
        fig = plot_reference(data, kind, cases, durations, opts.get("case_labels") or {},
                             title, reference, label, fuel_campaign=is_fuel)
        stem = f"reference_duration_{label}_{kind}_{VARIANT}_{WEATHER}_linear"
        for extension in ("png", "svg"):
            path = directory / f"{stem}.{extension}"
            fig.savefig(path, dpi=200, bbox_inches="tight")
            print(f"wrote {path}")
        plt.close(fig)


if __name__ == "__main__":
    main(*sys.argv[1:])
