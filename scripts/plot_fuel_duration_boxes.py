# SPDX-License-Identifier: MIT
"""Shedding in the hours with shedding: one box per fuel case, event duration and weather
year, for DK2 electricity and DK2 district heat.

The fuel-campaign version of plot_duration_boxes.py (which stays as it is for the
interconnector campaign; this script only imports its drawing function). Standalone (not
part of the Snakemake workflow), one network variant (disruption.default_variant, e.g.
2025). Per kind, three stacked panels with a shared y-axis: the reference and the oil
cuts, the gas cuts, the biomass cuts (-33/-66/-100 %).
  x       = case groups; inside a case the durations 1 h, 1 d, 1 w, 30 d, 90 d; inside a
            duration one box per weather year, coloured by weather year
  box     = DK2's shedding (MW) over the hours WITH shedding in the whole simulated year:
            box 25-75 %, line = median, whiskers = min-max (top = peak)
  x mark  = solved, but no shedding all year; nothing = not solved
  kinds   = electricity: the low-voltage load-shedding generator (all electricity uses)
            district heat: the load-shedding generator on the urban central heat bus
            (rural and urban decentral heat are left out: they shed anyway by
            construction of the household heat model)
  right   = electricity: % of DK2 peak total electricity demand (as plot_duration_boxes.py);
            district heat: % of DK2 peak district heat demand; both read from the
            variant's no-disruption network of the reference weather year
Hours at or below plotting.shed_noise_mw are not shedding (same rule as the other
duration plots). Each weather year picks its own event windows (event_windows.csv).
A second figure per kind has one panel with only the reference and the three -100 %
cases (plotting.fuel_duration_spread.focus_pct, default 100).

Hourly shedding is cached in the CSVs below; a network is only reloaded when it is new or
its file changed. Run from the repository root, config files merged in order (common
file first)::

    python scripts/plot_fuel_duration_boxes.py config/config.disruption_common.yaml config/config.fuel_disruption.yaml

Output: {output_root}/fuel/plots/duration_boxes/
    fuel_duration_boxes_<label>_<kind>_<variant>.png
    fuel_duration_boxes_<label>_<kind>_<variant>_<pct>pct.png   reference + -<pct> % cases
    fuel_duration_boxes_<label>_<variant>_hourly.csv   one row per hour with shedding (cache)
    fuel_duration_boxes_<label>_<variant>_runs.csv     one row per solved run (cache)
    fuel_duration_boxes_<label>_<variant>_references.csv   right-hand axis 100 % (cache)
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pypsa

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.disruption_plot_helpers import (  # noqa: E402
    BASE, event_cells, load_config, ordered_years,
)
from scripts.plot_duration_boxes import box_plot  # noqa: E402
from scripts.outage_helpers import missing_demand, region_balance  # noqa: E402
from scripts.plot_fuel_duration_spread import KINDS, heat_demand  # noqa: E402

CONFIGS = ["config/config.disruption_common.yaml", "config/config.fuel_disruption.yaml"]
RUN_COLS = ["weather_year", "case", "duration_hours", "path", "network_mtime"]
HOURLY_COLS = ["path", "network_mtime", "kind", "snapshot", "shed_MW"]
REF_COLS = ["path", "network_mtime", "power_peak_MW", "heat_peak_MW"]


def hourly_shedding(n, region, noise):
    """-> {kind: hourly shedding (MW) of the region, only hours above `noise`}."""
    gens = n.generators
    bus_carrier = gens.bus.map(n.buses.carrier)
    in_region = gens.bus.map(n.buses.location).eq(region) | gens.bus.eq(region)
    out = {}
    for kind, (carrier, on_bus, _, _) in KINDS.items():
        mask = in_region & gens.carrier.eq(carrier)
        if on_bus is not None:
            mask &= bus_carrier.eq(on_bus)
        shed = (n.generators_t.p.reindex(columns=gens.index[mask], fill_value=0.0)
                .fillna(0.0).clip(lower=0).sum(axis=1))
        out[kind] = shed[shed > noise]
    return out


def collect(cfg, variant, region, noise, runs_csv, hourly_csv):
    """-> (runs: one row per solved weather year, case and duration; hourly: shed_MW per
    hour with shedding, keyed by path and kind). The baseline is one network for all
    durations."""
    old_runs = (pd.read_csv(runs_csv, dtype={"weather_year": str, "network_mtime": "int64"})
                if runs_csv.exists() else pd.DataFrame(columns=RUN_COLS))
    old_hourly = (pd.read_csv(hourly_csv, dtype={"network_mtime": "int64"})
                  if hourly_csv.exists() else pd.DataFrame(columns=HOURLY_COLS))
    cached = set(zip(old_runs.path, old_runs.network_mtime))
    runs, hourly, seen = [], [], set()
    for cell in event_cells(cfg):
        if cell["variant"] != variant:
            continue
        for case, path in cell["paths"].items():
            if not path.exists():
                continue
            key = (str(path), path.stat().st_mtime_ns)
            runs.append(dict(zip(RUN_COLS, (cell["year"], case, cell["hours"]) + key)))
            if key in seen:
                continue
            seen.add(key)
            if key in cached:
                hourly.append(old_hourly[(old_hourly.path == key[0])
                                         & (old_hourly.network_mtime == key[1])])
                continue
            print(f"loading {path}")
            for kind, shed in hourly_shedding(pypsa.Network(path), region, noise).items():
                hourly.append(pd.DataFrame({"path": key[0], "network_mtime": key[1],
                                            "kind": kind, "snapshot": shed.index.astype(str),
                                            "shed_MW": shed.to_numpy()}))
    runs = pd.DataFrame(runs, columns=RUN_COLS)
    hourly = (pd.concat(hourly, ignore_index=True) if hourly
              else pd.DataFrame(columns=HOURLY_COLS))
    return runs, hourly[HOURLY_COLS]


def references(runs, reference, region, noise, cache_csv):
    """-> (peak total electricity demand MW, peak district heat demand MW) from the variant's
    no-disruption network of the reference weather year (any solved year if missing)."""
    base = runs[runs.case == BASE]
    if base.empty:
        return None, None
    pick = base[base.weather_year == reference]
    r = (pick if len(pick) else base).iloc[0]
    key = (r.path, int(r.network_mtime))
    if cache_csv.exists():
        old = pd.read_csv(cache_csv, dtype={"network_mtime": "int64"})
        old = old.reindex(columns=REF_COLS).dropna()   # an older cache: read again
        hit = old[(old.path == key[0]) & (old.network_mtime == key[1])]
        if len(hit):
            return float(hit.power_peak_MW.iloc[0]), float(hit.heat_peak_MW.iloc[0])
    print(f"reference values from {r.path}")
    n = pypsa.Network(r.path)
    heat = heat_demand(n, region)
    power = missing_demand(region_balance(n, region, "power", noise)).demand_MW
    vals = (float(power.max()), float(heat.max()) if len(heat) else 0.0)
    pd.DataFrame([dict(zip(REF_COLS, key + vals))]).to_csv(cache_csv, index=False)
    return vals


def add_heat_axis(ax, peak, label):
    """Right-hand axis: the same MW as % of the region's peak district heat demand."""
    k = 100 / peak
    tw = ax.twinx()
    lo, hi = ax.get_ylim()
    tw.set_ylim(lo * k, hi * k)
    tw.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f} %"))
    tw.set_ylabel(f"% of {label} peak district heat demand\n(100 % = {peak:,.0f} MW)",
                  fontsize=9)
    tw.spines["top"].set_visible(False)


def relabel(fig, n_panels, kind, label):
    """Fuel wording on the imported box plot: y-label, 'no fuel cut' tick."""
    what = KINDS[kind][3]
    for ax in fig.axes[:n_panels]:
        ax.set_ylabel(f"{what} (MW) in {label}\nin hours with {what} (whole year)")
        ticks = [t.get_text() for t in ax.get_xticklabels()]
        ax.set_xticks(ax.get_xticks(),
                      ["no\nfuel cut" if t == "no\noutage" else t for t in ticks], fontsize=7.5)
        for t in ax.texts:  # case-group names: "biomass -33 %" -> two lines (no overlap)
            if " -" in t.get_text():
                t.set_text(t.get_text().replace(" -", "\n-"))


def main(*config_paths):
    cfg = load_config(config_paths or CONFIGS)["disruption"]
    if cfg["campaign"] != "fuel":
        raise ValueError("Load config.fuel_disruption.yaml after the common config.")
    opts = cfg.get("plotting", {})
    region, label = opts.get("region", "DK0 0AC"), opts.get("region_label", "DK2")
    noise = float(opts.get("shed_noise_mw", 0.1))
    labels = opts.get("case_labels") or {}
    focus_pct = int((opts.get("fuel_duration_spread") or {}).get("focus_pct", 100))
    variant = str(cfg["default_variant"])
    years = ordered_years(cfg)
    fig_dir = Path(cfg["output_root"]) / cfg["campaign"] / "plots" / "duration_boxes"
    fig_dir.mkdir(parents=True, exist_ok=True)
    stem = fig_dir / f"fuel_duration_boxes_{label}_{variant}"
    runs_csv, hourly_csv = Path(f"{stem}_runs.csv"), Path(f"{stem}_hourly.csv")

    runs, hourly = collect(cfg, variant, region, noise, runs_csv, hourly_csv)
    if runs.empty:
        print(f"nothing solved yet for {variant}")
        return
    runs.to_csv(runs_csv, index=False)
    hourly.to_csv(hourly_csv, index=False)
    stems = list(dict.fromkeys(c for c in runs.case if c != BASE))
    fuels = list(dict.fromkeys(c.split("_")[0] for c in stems))
    panels = [([BASE] if i == 0 else []) + [c for c in stems if c.split("_")[0] == f]
              for i, f in enumerate(fuels)]
    focus = [c for c in stems if c.endswith(f"_{focus_pct}pct")]
    durations = sorted(int(h) for h in runs.duration_hours.unique())
    power_peak, heat_peak = references(runs, years[0], region, noise, Path(f"{stem}_references.csv"))
    figures = [(panels, "")] + ([([[BASE] + focus], f"_{focus_pct}pct")] if focus else [])
    for kind, (_, _, title_kind, what) in KINDS.items():
        h = hourly[hourly.kind == kind]
        title = (f"{title_kind} in {label}: {what} in the hours with {what}, by fuel case, "
                 f"fuel-cut duration and weather year: {variant}")
        for parts, suffix in figures:
            fig = box_plot(runs, h, years, [BASE] + stems, durations, labels, title,
                           panels=parts, peak=power_peak if kind == "electricity" else None,
                           label=label)
            relabel(fig, len(parts), kind, label)
            if kind == "district_heat" and heat_peak:
                for ax in fig.axes[:len(parts)]:
                    add_heat_axis(ax, heat_peak, label)
            png = Path(f"{fig_dir}/fuel_duration_boxes_{label}_{kind}_{variant}{suffix}.png")
            fig.savefig(png, dpi=200, bbox_inches="tight")
            plt.close(fig)
            print(f"wrote {png}")


if __name__ == "__main__":
    main(*sys.argv[1:])
