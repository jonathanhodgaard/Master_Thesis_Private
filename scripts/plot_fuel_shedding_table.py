# SPDX-License-Identifier: MIT
"""When does DK2 shed in the fuel campaign? A fuel-case x duration table, green = no
shedding, red = shedding; one table for electricity, one for district heating.

The fuel-campaign version of plot_shedding_table.py. Standalone (not part of the
Snakemake workflow). One pair of figures per network variant and weather year:
  rows    = no-disruption baseline (reference) + the fuel cases (oil/gas/biomass x
            capacity cut, in config order)
  columns = event durations (1 h, 1 d, 1 w, 30 d, 90 d); the header shows each
            duration's event window
  cell    = red if DK2's shedding exceeds plotting.shed_noise_mw (default 0.1 MW) in ANY
            hour of the whole simulated year, also outside the event; green otherwise;
            grey = not solved. Text: energy not served (MWh) and peak (MW) over the year.
  figures = electricity: the low-voltage load-shedding generator (all electricity uses)
            district heating: the load-shedding generator on the urban central heat bus
Rural and urban decentral heat are left out: by construction of the household heat
model they shed anyway. As the whole year is counted, the reference row is the same in
every column; if it is red, shedding in that table is not (only) caused by the fuel cut.
Figures of a variant/weather year without any solved fuel case are skipped.

Reads {output_root}/base_cases/{variant}/{weather_year}/event_windows.csv and the
network_solved.nc files that exist. Run from the repository root, config files merged
in order (common file first)::

    python scripts/plot_fuel_shedding_table.py config/config.disruption_common.yaml config/config.fuel_disruption.yaml

Output: {output_root}/fuel/plots/shedding_table/
    fuel_shedding_table_<label>_<kind>_<variant>_<year>.png   kind = electricity, district_heat
    fuel_shedding_table_<label>.csv     one row per variant, weather year, duration and case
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
    BASE, case_label, duration_label, event_cells, load_config,
)
from scripts.plot_shedding_table import GREEN, GREY, RED  # noqa: E402

CONFIGS = ["config/config.disruption_common.yaml", "config/config.fuel_disruption.yaml"]
# kind -> (shedding generator carrier, bus carrier or None = any, title, legend noun)
KINDS = {
    "electricity": ("load-shedding-electricity", None, "Electricity load shedding",
                    "electricity load shedding"),
    "district_heat": ("load-shedding-heat", "urban central heat",
                      "District heating (urban central heat) shedding", "district heat shedding"),
}


def shedding(n, region, noise):
    """-> {kind: (energy not served MWh, peak MW)} of the region over every snapshot of
    the network (the whole simulated year). Hours at or below `noise` count as 0."""
    gens = n.generators
    bus_carrier = gens.bus.map(n.buses.carrier)
    in_region = gens.bus.map(n.buses.location).eq(region) | gens.bus.eq(region)
    weights = n.snapshot_weightings.generators
    out = {}
    for kind, (carrier, on_bus, _, _) in KINDS.items():
        mask = in_region & gens.carrier.eq(carrier)
        if on_bus is not None:
            mask &= bus_carrier.eq(on_bus)
        shed = (n.generators_t.p.reindex(columns=gens.index[mask], fill_value=0.0)
                .fillna(0.0).clip(lower=0).sum(axis=1))
        shed = shed.where(shed > noise, 0.0)
        out[kind] = (float((shed * weights.reindex(shed.index).fillna(1.0)).sum()),
                     float(shed.max()) if len(shed) else 0.0)
    return out


def table_plot(t, cases, durations, windows, labels, title, noun):
    """t: DataFrame indexed by (case, duration_hours) with ens_MWh, peak_MW, shed
    (NaN = not solved). windows: {hours: (start, end)} of the event."""
    fig, ax = plt.subplots(figsize=(2.0 * len(durations) + 2.4, 0.55 * len(cases) + 1.7),
                           constrained_layout=True)
    for i, case in enumerate(cases):
        y = len(cases) - 1 - i
        for j, hours in enumerate(durations):
            row = t.loc[(case, hours)] if (case, hours) in t.index else None
            if row is None or pd.isna(row.ens_MWh):
                color, text = GREY, "not solved"
            elif row.shed:
                color, text = RED, f"{row.ens_MWh:,.0f} MWh\npeak {row.peak_MW:,.0f} MW"
            else:
                color, text = GREEN, "no shedding"
            ax.add_patch(plt.Rectangle((j, y), 1, 1, facecolor=color, edgecolor="white", lw=2))
            ax.text(j + 0.5, y + 0.5, text, ha="center", va="center", fontsize=7.5,
                    color="#1a1a1a" if color != GREY else "#6e6e6e")
    # lines below the reference row and between fuels
    fuel_of = [c.split("_")[0] for c in cases]
    for i in range(1, len(cases)):
        if cases[i - 1] == BASE or fuel_of[i] != fuel_of[i - 1]:
            ax.axhline(len(cases) - i, color="#1a1a1a", lw=1.2 if cases[i - 1] == BASE else 0.8)
    ax.set_xlim(0, len(durations))
    ax.set_ylim(0, len(cases))
    heads = []
    for hours in durations:
        head = duration_label(hours)
        if hours in windows:
            start, end = windows[hours]
            last = end - pd.Timedelta(hours=1)
            head += (f"\nevent {start:%d %b %H:%M}" if hours < 24
                     else f"\nevent {start:%d %b} – {last:%d %b}")
        heads.append(head)
    ax.set_xticks([j + 0.5 for j in range(len(durations))], heads, fontsize=8.5)
    ax.set_yticks([len(cases) - 0.5 - i for i in range(len(cases))],
                  [case_label(c, labels) + (" (reference)" if c == BASE else "") for c in cases],
                  fontsize=9)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, fontsize=10)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (GREEN, RED, GREY)]
    fig.legend(handles, [f"no {noun} all year", f"{noun} (MWh not served, peak), whole year",
                         "not solved"],
               loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    return fig


def main(*config_paths):
    cfg = load_config(config_paths or CONFIGS)["disruption"]
    if cfg["campaign"] != "fuel":
        raise ValueError("Load config.fuel_disruption.yaml after the common config.")
    opts = cfg.get("plotting", {})
    region, label = opts.get("region", "DK0 0AC"), opts.get("region_label", "DK2")
    noise = float(opts.get("shed_noise_mw", 0.1))
    labels = {BASE: "no fuel cut", **(opts.get("case_labels") or {})}
    fig_dir = Path(cfg["output_root"]) / cfg["campaign"] / "plots" / "shedding_table"
    fig_dir.mkdir(parents=True, exist_ok=True)

    rows, windows, cache = [], {}, {}
    for cell in event_cells(cfg):
        windows[(cell["variant"], cell["year"], cell["hours"])] = (cell["start"], cell["end"])
        for case, path in cell["paths"].items():
            if path.exists() and path not in cache:   # the baseline serves every duration
                print(f"loading {path}")
                cache[path] = shedding(pypsa.Network(path), region, noise)
            for kind in KINDS:
                ens, peak = cache[path][kind] if path in cache else (float("nan"),) * 2
                rows.append({"variant": cell["variant"], "weather_year": cell["year"],
                             "kind": kind, "case": case, "duration_hours": cell["hours"],
                             "event_start": cell["start"], "event_end": cell["end"],
                             "ens_MWh": ens, "peak_MW": peak})
    if not rows:
        print("nothing to plot: no event windows yet")
        return
    t = pd.DataFrame(rows)
    t["shed"] = t.peak_MW > noise
    t.to_csv(fig_dir / f"fuel_shedding_table_{label}.csv", index=False, float_format="%.1f")
    for (variant, year), g in t.groupby(["variant", "weather_year"], sort=False):
        if not g[g.case != BASE].ens_MWh.notna().any():
            print(f"skipping {variant} {year}: no fuel case solved")
            continue
        cases = list(dict.fromkeys(g.case))
        durations = sorted(g.duration_hours.unique())
        win = {h: w for (v, y, h), w in windows.items() if (v, y) == (variant, year)}
        for kind, (_, _, title, noun) in KINDS.items():
            k = g[g.kind == kind].drop_duplicates(["case", "duration_hours"])
            fig = table_plot(k.set_index(["case", "duration_hours"]), cases, durations, win,
                             labels, f"{title} in {label} over the whole year, "
                                     f"fuel cuts: {variant}, weather {year}", noun)
            png = fig_dir / f"fuel_shedding_table_{label}_{kind}_{variant}_{year}.png"
            fig.savefig(png, dpi=200, bbox_inches="tight")
            plt.close(fig)
            print(f"wrote {png}")


if __name__ == "__main__":
    main(*sys.argv[1:])
