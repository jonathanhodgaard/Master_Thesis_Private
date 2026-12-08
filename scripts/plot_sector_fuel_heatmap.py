# SPDX-License-Identifier: MIT
"""Which DK2 sector is most vulnerable to which fuel shortage: one sector x fuel-cut
heatmap per event duration, for one network variant and one weather year.

  rows    = DK2 sectors, each the total over everything feeding it, read from where the
            shedding generators sit:
              electricity        one low-voltage generator, all uses
              district heating   urban central heat bus (incl. industry heat on that bus)
              individual heat    rural + urban decentral heat, all household technologies
              industry           gas, solid biomass, naphtha and H2 for industry
              transport          OIL-based transport only: land transport oil, kerosene
                                 for aviation, shipping oil. No EVs (they have no
                                 separately attributable shedding generator) and no
                                 shipping methanol (in 'other fuel demand')
              agriculture        agriculture machinery oil
              hydrogen processes H2 used by conversion processes
            Industry/agriculture electricity and heat stay in the electricity and heat rows:
            they share a shedding generator there and cannot be split out.
  columns = fuel (gas, oil, biomass) x capacity cut (33/66/100 %)
  cell    = share of the sector's demand during the event left unserved, minus the
            no-disruption baseline in the same hours:
                (unserved_case - unserved_baseline) / demand
            demand = the shedding generator's bound p_nom * p_max_pu (the load it can shed);
            for hydrogen processes = H2 actually used by processes in the baseline
  hatched = run not solved (yet)
Sectors with no demand in the event window are left out. The colour scale is the same
in all five figures, so the durations compare directly.

Standalone (not part of the Snakemake workflow). Run from the repository root, config
files merged in order (common file first)::

    python scripts/plot_sector_fuel_heatmap.py config/config.disruption_common.yaml config/config.fuel_disruption.yaml --variant 2025 --year 2013-2014

--variant/--year default to disruption.default_variant / default_weather_year.
Per-run sector energies are cached in the CSV below; a network is only reloaded when it
is new or its file changed.

Output: {output_root}/fuel/plots/sector_heatmap/
    sector_heatmap_<label>_<variant>_<year>_<hours>h.png   one figure per duration
    sector_heatmap_<label>_<variant>_<year>.csv            one row per run x sector (cache)
"""
import argparse
import gc
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.hydrogen_balance_shedding import coefficient  # noqa: E402
from scripts.disruption_plot_helpers import load_config  # noqa: E402
from scripts.disruption_plot_helpers import BASE, duration_label, event_cells  # noqa: E402

CONFIGS = ["config/config.disruption_common.yaml", "config/config.fuel_disruption.yaml"]

# Transport row: oil-based transport only (no EVs, no shipping methanol)
TRANSPORT = "Transport (oil only, no EVs)"

# Row order of the heatmap (sectors without demand in the window are dropped).
SECTORS = [
    "Electricity (all uses)",
    "District heating",
    "Individual heat",
    "Industry",
    TRANSPORT,
    "Agriculture machinery",
    "Hydrogen processes",
    "Other fuel demand",
]
FUEL_SECTOR = {
    "gas for industry": "Industry",
    "solid biomass for industry": "Industry",
    "naphtha for industry": "Industry",
    "coal for industry": "Industry",
    "industry methanol": "Industry",
    "H2": "Industry",        # H2 for industry Load on the H2 bus
    "NH3": "Industry",
    "land transport oil": TRANSPORT,
    "kerosene for aviation": TRANSPORT,
    "shipping oil": TRANSPORT,
    # shipping methanol (2030+) is not oil: it falls to "Other fuel demand"
    "agriculture machinery oil": "Agriculture machinery",
}
FUEL_ORDER = ["gas", "oil", "biomass"]
CACHE_COLS = ["path", "network_mtime", "start", "end", "sector", "demand_MWh", "unserved_MWh",
              "cache_version"]
CACHE_VERSION = 3   # raise when sector energies change meaning (3: transport = oil only)

# Sequential blue ramp, light -> dark; exact zero is drawn as the empty surface colour.
CMAP = LinearSegmentedColormap.from_list(
    "unserved", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
NORM = PowerNorm(gamma=0.5, vmin=0, vmax=100)   # resolves the small shares too
ZERO_PCT = 0.05                                  # |share| below this counts as no change
EMPTY, MISSING, INK, MUTED = "#f4f4f2", "#d9d9d6", "#1f1f1f", "#6b6b6b"


def sector_of(n, name, fuel_records):
    """Sector of one load-shedding generator (None = not a demand sector)."""
    carrier = n.generators.at[name, "carrier"]
    bus = n.generators.at[name, "bus"]
    if carrier == "load-shedding-electricity":
        return "Electricity (all uses)"
    if carrier == "load-shedding-heat":
        if n.buses.at[bus, "carrier"] == "urban central heat":
            return "District heating"
        # rural + urban decentral heat, incl. the household technology buses
        # (e.g. "DK0 0AC rural heat | gas boiler household heat")
        return "Individual heat"
    if carrier == "load-shedding-hydrogen-balance":
        return "Hydrogen processes"
    if carrier.startswith("load-shedding-fuel-"):
        demand_carrier = fuel_records.get(name, {}).get("demand_carrier", n.buses.at[bus, "carrier"])
        return FUEL_SECTOR.get(demand_carrier, "Other fuel demand")
    return None


def sector_energy(n, region, start, end):
    """-> DataFrame sector, demand_MWh, unserved_MWh in [start, end) for the region."""
    hours = n.snapshots[(n.snapshots >= start) & (n.snapshots < end)]
    if hours.empty:
        raise ValueError(f"No snapshots in {start} - {end}.")
    w = n.snapshot_weightings.generators.loc[hours]
    gens = n.generators
    location = gens.bus.map(n.buses.location)
    names = gens.index[gens.carrier.str.startswith("load-shedding", na=False)
                       & (location.eq(region) | gens.bus.eq(region))]
    fuel_records = n.meta.get("fuel_demand_shedding", {}) or {}
    h2_records = n.meta.get("hydrogen_balance_shedding", {}) or {}
    pmax = n.get_switchable_as_dense("Generator", "p_max_pu", hours)
    shed = n.generators_t.p.reindex(index=hours, columns=names, fill_value=0).fillna(0).clip(lower=0)
    rows = []
    for name in names:
        sector = sector_of(n, name, fuel_records)
        if sector is None:
            continue
        if sector == "Hydrogen processes":
            # The generator bound is a capacity envelope, not a demand: use process H2 use.
            use = pd.Series(0.0, index=hours)
            for term in h2_records.get(name, {}).get("terms", []):
                flow = n.links_t.p0.reindex(index=hours, columns=[term["link"]], fill_value=0)[term["link"]]
                use += flow.clip(lower=0) * coefficient(n, term, hours)
            demand = float((use * w).sum())
        else:
            demand = float((pmax[name] * gens.at[name, "p_nom"] * w).sum())
        rows.append({"sector": sector, "demand_MWh": demand,
                     "unserved_MWh": float((shed[name] * w).sum())})
    table = pd.DataFrame(rows, columns=["sector", "demand_MWh", "unserved_MWh"])
    return table.groupby("sector", as_index=False).sum()


def collect(cfg, variant, year, region, cache_csv, durations=None, cases=None):
    """-> (runs, energy). runs: one row per (duration, case) incl. the baseline, with its
    path and whether it is solved. energy: cached sector energies per (path, window)."""
    import pypsa

    old = (pd.read_csv(cache_csv, dtype={"network_mtime": "int64"})
           if cache_csv.exists() else pd.DataFrame(columns=CACHE_COLS))
    if len(old) and ("cache_version" not in old or old.cache_version.ne(CACHE_VERSION).any()
                     or not old.sector.isin(SECTORS).all()):
        print("sector grouping changed: rebuilding the cache")
        old = pd.DataFrame(columns=CACHE_COLS)
    old_keys = set(zip(old.path, old.network_mtime, old.start, old.end))
    # Only the selected variant/weather year (keeps event_cells quiet about the others).
    cfg = {**cfg, "variants": {k: v for k, v in cfg["variants"].items() if str(k) == variant},
           "weather_years": {year: cfg["weather_years"][year]}}
    runs, fresh, keep = [], [], set()
    requests = {}  # group all windows per file, so only ONE network is resident
    for cell in event_cells(cfg):
        if durations is not None and cell["hours"] not in durations:
            continue
        start, end = str(cell["start"]), str(cell["end"])
        for case, path in cell["paths"].items():
            if cases is not None and case != BASE and case not in cases:
                continue
            solved = path.exists()
            runs.append({"hours": cell["hours"], "case": case, "path": str(path),
                         "start": start, "end": end, "solved": solved})
            if not solved:
                continue
            mtime = path.stat().st_mtime_ns
            key = (str(path), mtime, start, end)
            keep.add(key)
            if key in old_keys:
                continue
            requests.setdefault((str(path), mtime), {})[(start, end)] = (cell["start"], cell["end"])
    for (path, mtime), windows in requests.items():
        gc.collect()  # PyPSA networks contain cycles; release the previous one before loading
        print(f"reading {path}")
        n = pypsa.Network(path)
        try:
            for (start, end), window in windows.items():
                table = sector_energy(n, region, *window)
                fresh.append(table.assign(path=path, network_mtime=mtime, start=start, end=end,
                                          cache_version=CACHE_VERSION))
        finally:
            del n
            gc.collect()
    if old.empty:
        old = pd.DataFrame(columns=CACHE_COLS)
    # Series mask: an empty plain list would select zero COLUMNS instead of zero rows
    kept = old[pd.Series([k in keep for k in zip(old.path, old.network_mtime, old.start, old.end)],
                         index=old.index, dtype=bool)]
    energy = pd.concat([kept, *fresh], ignore_index=True)[CACHE_COLS]
    return pd.DataFrame(runs), energy


def shares(runs, energy, hours):
    """-> (share %, unserved GWh above baseline, solved flag), sector x case for one duration."""
    sel = runs[runs.hours.eq(hours)]
    base_path = sel.loc[sel.case.eq(BASE), "path"].iloc[0]
    e = energy[energy.start.eq(sel.start.iloc[0]) & energy.end.eq(sel.end.iloc[0])]
    base = e[e.path.eq(base_path)].set_index("sector")
    cases = [c for c in sel.case if c != BASE]
    share = pd.DataFrame(np.nan, index=SECTORS, columns=cases)
    extra = share.copy()
    solved = pd.Series(sel.set_index("case").solved.reindex(cases).to_numpy(), index=cases)
    if base.empty:
        return share, extra, solved & False
    for case in cases:
        if not solved[case]:
            continue
        path = sel.loc[sel.case.eq(case), "path"].iloc[0]
        run = e[e.path.eq(path)].set_index("sector")
        demand = base.demand_MWh
        delta = run.unserved_MWh.reindex(demand.index, fill_value=0) - base.unserved_MWh
        share.loc[demand.index, case] = (100 * delta / demand.where(demand > 0)).to_numpy()
        extra.loc[demand.index, case] = (delta / 1e3).to_numpy()
    keep = base.index[base.demand_MWh > 0]
    order = [s for s in SECTORS if s in keep]
    return share.loc[order], extra.loc[order], solved


def ordered_cases(cases):
    """gas/oil/biomass, each by increasing cut: [(case, fuel, pct)]."""
    parsed = []
    for case in cases:
        m = re.fullmatch(r"(.+)_(\d+)pct", case)
        if m:
            parsed.append((case, m[1], int(m[2])))
    rank = {f: i for i, f in enumerate(FUEL_ORDER)}
    return sorted(parsed, key=lambda x: (rank.get(x[1], 99), x[1], x[2]))


def heatmap(share, extra, solved, title, subtitle):
    cols = ordered_cases(share.columns)
    sectors = list(share.index)
    gap = 0.35  # extra space between fuel groups
    x, xpos, last = 0.0, [], None
    for _, fuel, _ in cols:
        if last is not None and fuel != last:
            x += gap
        xpos.append(x)
        x += 1
        last = fuel
    width, height = x, len(sectors)
    # Fixed margins in inches, so the layout holds for any number of sector rows.
    top_in, bottom_in, left_in, right_in = 1.35, 1.0, 2.3, 0.3
    fig_w = 1.0 * width + left_in + right_in + 1.3
    fig_h = 0.62 * height + top_in + bottom_in
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    fig.set_layout_engine("none")  # the repo matplotlibrc sets figure.autolayout: True
    fig.subplots_adjust(left=left_in / fig_w, right=1 - right_in / fig_w,
                        top=1 - top_in / fig_h, bottom=bottom_in / fig_h)
    for j, (case, fuel, pct) in enumerate(cols):
        for i, sector in enumerate(sectors):
            y = height - 1 - i
            value = share.at[sector, case]
            if not solved[case]:
                face, hatch, text = MISSING, "////", None
            elif np.isnan(value) or abs(value) < ZERO_PCT:
                face, hatch, text = EMPTY, None, None
            else:
                face, hatch = CMAP(NORM(min(max(value, 0), 100))), None
                gwh = extra.at[sector, case]
                amount = f"{gwh:.1f} GWh" if abs(gwh) >= 0.1 else f"{gwh * 1e3:.0f} MWh"
                text = f"{value:.0f} %\n{amount}" if abs(value) >= 1 else f"{value:.1f} %\n{amount}"
            ax.add_patch(Rectangle((xpos[j], y), 1, 1, facecolor=face, edgecolor="white",
                                   linewidth=2, hatch=hatch))
            if text:
                dark = NORM(min(max(value, 0), 100)) > 0.55
                ax.text(xpos[j] + 0.5, y + 0.5, text, ha="center", va="center",
                        fontsize=7.5, linespacing=1.15, color="white" if dark else INK)
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.set_yticks([height - 0.5 - i for i in range(height)], sectors, fontsize=9)
    ax.set_xticks([p + 0.5 for p in xpos], [f"−{pct} %" for _, _, pct in cols], fontsize=9)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for fuel in dict.fromkeys(f for _, f, _ in cols):
        idx = [j for j, c in enumerate(cols) if c[1] == fuel]
        mid = (xpos[idx[0]] + xpos[idx[-1]] + 1) / 2
        ax.text(mid, height + 0.25, f"{fuel.capitalize()} cut", ha="center", va="bottom",
                fontsize=10, fontweight="bold", color=INK)
    ax.set_xlabel("Capacity cut of DK2 equipment burning the fuel", fontsize=9, color=MUTED)
    sm = plt.cm.ScalarMappable(norm=NORM, cmap=CMAP)
    bar = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02, ticks=[0, 1, 5, 10, 25, 50, 100])
    bar.set_label("Demand left unserved, above baseline (%)", fontsize=9)
    bar.ax.tick_params(labelsize=8)
    bar.outline.set_visible(False)
    handles = [Rectangle((0, 0), 1, 1, facecolor=EMPTY, edgecolor=MUTED, linewidth=0.5),
               Rectangle((0, 0), 1, 1, facecolor=MISSING, hatch="////", edgecolor=MUTED, linewidth=0.5)]
    fig.legend(handles, ["no change from baseline", "not solved"], loc="lower left",
               bbox_to_anchor=(left_in / fig_w, 0.08 / fig_h), ncol=2, frameon=False, fontsize=8)
    fig.text(0.15 / fig_w, 1 - 0.2 / fig_h, title, ha="left", va="top",
             fontsize=12, fontweight="bold", color=INK)
    fig.text(0.15 / fig_w, 1 - 0.52 / fig_h, subtitle, ha="left", va="top", fontsize=9, color=MUTED)
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("configs", nargs="*", default=CONFIGS)
    parser.add_argument("--variant")
    parser.add_argument("--year")
    args = parser.parse_args(argv)
    cfg = load_config(args.configs or CONFIGS)["disruption"]
    if cfg.get("campaign") != "fuel":
        raise ValueError("Load config/config.fuel_disruption.yaml after the common config.")
    opts = cfg.get("plotting", {})
    region, label = opts.get("region", "DK0 0AC"), opts.get("region_label", "DK2")
    variant = str(args.variant or cfg["default_variant"])
    year = str(args.year or cfg["default_weather_year"])
    if variant not in map(str, cfg["variants"]) or year not in cfg["weather_years"]:
        raise ValueError(f"Unknown variant/weather year {variant}/{year}.")
    fig_dir = Path(cfg["output_root"]) / "fuel" / "plots" / "sector_heatmap"
    fig_dir.mkdir(parents=True, exist_ok=True)
    stem = f"sector_heatmap_{label}_{variant}_{year}"
    cache_csv = fig_dir / f"{stem}.csv"

    runs, energy = collect(cfg, variant, year, region, cache_csv)
    if runs.empty:
        print(f"no event windows for {variant}/{year} yet")
        return
    energy.to_csv(cache_csv, index=False)
    for hours in sorted(runs.hours.unique()):
        sel = runs[runs.hours.eq(hours)]
        if not sel.loc[sel.case.eq(BASE), "solved"].any():
            print(f"{hours} h: baseline not solved, skipped")
            continue
        share, extra, solved = shares(runs, energy, hours)
        start, end = pd.Timestamp(sel.start.iloc[0]), pd.Timestamp(sel.end.iloc[0])
        span = duration_label(int(hours)).rstrip("s").replace(" ", "-")
        title = f"Which {label} sector loses supply under a {span} fuel cut"
        subtitle = (f"Share of each sector's demand left unserved during the event, minus the "
                    f"no-disruption baseline | {variant}, weather {year}, event "
                    f"{start:%d %b %Y %H:%M} – {end:%d %b %Y %H:%M}")
        fig = heatmap(share, extra, solved, title, subtitle)
        png = fig_dir / f"{stem}_{int(hours)}h.png"
        fig.savefig(png, dpi=200, bbox_inches="tight")
        plt.close(fig)
        del fig
        gc.collect()
        print(f"wrote {png}")


if __name__ == "__main__":
    main()
