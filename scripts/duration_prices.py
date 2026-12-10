# SPDX-License-Identifier: MIT
"""Average electricity and heat price during an outage or fuel cut, against no outage.

Shared by plot_duration_spread.py, plot_fuel_duration_spread.py (every weather year) and
plot_reference_duration.py (2025, 2013-2014). Change in the average DK2 price (EUR/MWh)
over the OUTAGE HOURS only, against the no-outage run of the same network and weather year
in the SAME hours. Load-shedding prices are replaced as in plot_generator_profit.py
(normal_prices there): electricity by the cost of the most expensive DK2 plant running,
heat by the median normal price.
"""
import gc
import os

import pandas as pd
import pypsa

from scripts.disruption_plot_helpers import BASE, shedding_price_threshold
from scripts.plot_generator_profit import normal_prices

PRICE = "price_change"   # column of the panel, drawn when the table has price columns
PRICE_NAMES = {"electricity": "electricity price", "district_heat": "urban central heat price"}
PRICE_KEY = ["path", "network_mtime", "event_start", "event_end"]
PRICE_COLS = PRICE_KEY + ["electricity", "district_heat", "electricity_hours_replaced",
                          "district_heat_hours_replaced"]


def panel_label(kind, event="outage"):
    return f"change in average\n{PRICE_NAMES[kind]}\nduring the {event} (€/MWh)"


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


def save(rows, cache_csv):
    """Write the cache in one step: an interrupted job leaves the previous version."""
    cache_csv.parent.mkdir(parents=True, exist_ok=True)
    part = cache_csv.with_suffix(".part")
    pd.DataFrame(list(rows), columns=PRICE_COLS).to_csv(part, index=False)
    os.replace(part, cache_csv)


def collect_prices(table, region, cache_csv):
    """-> one row per (network, event window) of the table, columns PRICE_COLS. A network
    is only loaded when it is new or its file changed. The cache is shared: rows of
    networks that are not in the table are kept, and it is saved after every network."""
    wanted = table[PRICE_KEY].drop_duplicates().copy()
    for c in ("event_start", "event_end"):
        wanted[c] = wanted[c].map(lambda t: str(pd.Timestamp(t)))
    wanted = wanted.drop_duplicates()
    mtimes = dict(zip(wanted.path, wanted.network_mtime))
    cache = {}
    if cache_csv.exists():
        old = pd.read_csv(cache_csv, dtype={"network_mtime": "int64"})
        if set(PRICE_COLS) <= set(old.columns):
            for r in old[PRICE_COLS].itertuples(index=False, name=None):
                if mtimes.get(r[0], r[1]) == r[1]:   # else the network file has changed
                    cache[r[:len(PRICE_KEY)]] = r
    keys = list(wanted.itertuples(index=False, name=None))
    todo = {}
    for key in keys:
        if key not in cache:
            todo.setdefault(key[0], []).append(key)
    for i, (path, missing) in enumerate(todo.items(), 1):
        print(f"prices {i}/{len(todo)} from {path}", flush=True)
        n = pypsa.Network(path)
        for key in missing:
            values = average_prices(n, region, pd.Timestamp(key[2]), pd.Timestamp(key[3]))
            cache[key] = key + tuple(values[c] for c in PRICE_COLS[len(PRICE_KEY):])
        del n
        gc.collect()
        save(cache.values(), cache_csv)
    return pd.DataFrame([cache[k] for k in keys], columns=PRICE_COLS)


def add_prices(table, prices):
    """-> table plus, per row (its own kind; electricity when there is no kind column):
    price, base_price (no outage, same network, weather year and hours), price_change
    (EUR/MWh), price_change_pct."""
    out = table.copy()
    for c in ("event_start", "event_end"):
        out[c] = out[c].map(lambda t: str(pd.Timestamp(t)))
    found = prices.set_index(PRICE_KEY)
    kinds = out.kind if "kind" in out else pd.Series("electricity", index=out.index)
    keys = list(out[PRICE_KEY].itertuples(index=False, name=None))
    out["price"] = [found.at[k, kind] for k, kind in zip(keys, kinds)]
    out["price_hours_replaced"] = [found.at[k, f"{kind}_hours_replaced"]
                                   for k, kind in zip(keys, kinds)]
    cells = list(zip(out.variant.astype(str), out.weather_year, kinds, out.duration_hours))
    base = {cell: p for cell, p, case in zip(cells, out.price, out.case) if case == BASE}
    out["base_price"] = [base.get(cell, float("nan")) for cell in cells]
    out[PRICE] = out.price - out.base_price
    out["price_change_pct"] = (100 * out[PRICE] / out.base_price).where(out.base_price > 0)
    return out


def write_base_prices(ax, rows, short_label):
    """List the no-outage price per duration in the no-outage panel (lowest-highest over
    the weather years): the prices that the changes are measured from."""
    lines = ["price", "(€/MWh)"]
    for hours, g in rows.dropna(subset=["price"]).groupby("duration_hours"):
        low, high = f"{g.price.min():,.0f}", f"{g.price.max():,.0f}"
        lines.append(f"{short_label(hours)}: {low}" + (f"–{high}" if high != low else ""))
    ax.text(.5, .97, "\n".join(lines), fontsize=7, color="#444444", ha="center", va="top",
            transform=ax.transAxes, zorder=4,
            bbox=dict(facecolor="white", edgecolor="none", pad=1))


def price_limits(rows, room):
    """Linear y-limits with 0 always in view, also below 0. room: free share of the range
    above the highest value (and below the lowest, if negative)."""
    change = rows.loc[rows.case.ne(BASE), PRICE].dropna()
    low, high = min([0., *change]), max([0., *change])
    space = room * max(high - low, 1.)
    return (low - space if low < 0 else 0., high + space)
