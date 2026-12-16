# SPDX-License-Identifier: MIT
"""One DK2 capacity figure (2x2 sectors) per configured investment base network.

Run directly, or through ``sbatch run_duration_plots.sbatch capacities``::

    python scripts/plot_base_capacities.py config/config.disruption_common.yaml

Bars show installed output GW, not weather-dependent available/dispatch power.
Hatched bars denote storage discharge power; their second label is stored GWh
(before discharge losses). Time-varying conversion efficiencies use the
snapshot-weighted mean. Heat pumps operating backwards have heat at bus0 and
their p_nom_opt is already MW_th. Internal transfers and artificial supplies
are excluded. Household heating/tank clones are summed by carrier.
"""

import argparse
import hashlib
import logging
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pypsa

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.disruption_plot_helpers import load_config

PANELS = {
    "Electricity": ("AC", "low voltage"),
    "Urban central heat": ("urban central heat",),
    "Urban decentral heat": ("urban decentral heat",),
    "Rural heat": ("rural heat",),
}
VARIANT_LABELS = {"2025": "2025", "2035_wo_V2G": "2035 without V2G",
                  "2035_w_V2G": "2035 with V2G"}
# Readable axis labels (CSV keeps the model names). The heat system prefix is removed
# first, because the panel title already states it; see carrier_label().
HEAT_PREFIX = re.compile(r"^(urban central|urban decentral|rural) ")
CARRIER_LABELS = {
    "onwind": "Onshore wind", "offwind-ac": "Offshore wind", "offwind-dc": "Offshore wind (DC)",
    "offwind-float": "Offshore wind (floating)", "solar": "Utility-scale solar",
    "solar-hsat": "Utility-scale solar (tracking)", "solar rooftop": "Rooftop solar",
    "oil": "Oil power plants", "biomass": "Biomass power plants", "coal": "Coal power plants",
    "lignite": "Lignite power plants", "solid biomass CHP": "Biomass CHP",
    "battery discharger": "Grid-scale battery", "home battery discharger": "Home battery",
    "V2G": "Vehicle-to-grid", "air heat pump": "Air heat pumps", "ground heat pump": "Ground heat pumps",
    "resistive heater": "Resistive heaters", "gas boiler": "Gas boilers", "oil boiler": "Oil boilers",
    "biomass boiler": "Biomass boilers", "waste boiler": "Waste boilers",
    "water tanks discharger": "Water tanks", "water pits discharger": "Water pits",
    "H2 Electrolysis": "Electrolysis (waste heat)", "Fischer-Tropsch": "Fischer-Tropsch (waste heat)",
}
EXCLUDE = re.compile(r"load.?shedding|\bload\b|heat vent|distribution grid|"
                     r"household heat delivery|^AC$|^DC$", re.I)
STORAGE = re.compile(r"battery|water tanks|water pits|^H2$|H2 Store|hydrogen", re.I)
COLUMNS = ["panel", "carrier", "power_MW", "energy_MWh", "storage"]
FALLBACK_COLORS = ["#4477aa", "#ee6677", "#228833", "#ccbb44", "#66ccee",
                   "#aa3377", "#bbbbbb", "#6699cc", "#997700"]


def nominal(table, attribute):
    """Use solved capacity when present, preserving genuine optimised zeros."""
    original = table.get(attribute, pd.Series(0., index=table.index))
    return table.get(attribute + "_opt", original).fillna(original)


def mean_efficiency(n, names, attribute):
    values = n.links.loc[names, attribute].copy()
    varying = n.links_t.get(attribute, pd.DataFrame())
    dynamic = names.intersection(varying.columns)
    if len(dynamic):
        weights = n.snapshot_weightings.generators
        values.loc[dynamic] = varying[dynamic].mul(weights, axis=0).sum() / weights.sum()
    return values


def operating_bound(n, attribute):
    """Use dynamic bounds where supplied (reverse heat pumps set p_min_pu hourly)."""
    values = n.links[attribute].copy()
    varying = n.links_t.get(attribute, pd.DataFrame())
    dynamic = values.index.intersection(varying.columns)
    if len(dynamic):
        values.loc[dynamic] = (varying[dynamic].min() if attribute == "p_min_pu"
                               else varying[dynamic].max())
    return values


def collect_capacities(n, region):
    """Return output MW/storage MWh by sector/carrier plus unpaired stores.

    Storage energy is joined through the actual source bus, never by a name
    prefix. A source store is counted once per panel/carrier even if several
    parallel discharge Links feed the same sector.
    """
    buses = n.buses
    local = buses.index[buses.location.eq(region) | buses.index.to_series().eq(region)]
    if not len(local):
        raise ValueError(f"No buses for region {region!r}")
    stores = n.stores
    store_energy = nominal(stores, "e_nom").groupby(stores.bus).sum()
    storage_buses = set(buses.index[buses.carrier.str.contains(STORAGE, na=False)])
    storage_buses.update(stores.loc[stores.carrier.str.contains(STORAGE, na=False), "bus"])
    rows, energy_seen, represented = [], set(), set()

    def add(panel, carrier, power, source=None, energy=0., storage=False):
        if not np.isfinite(power) or power <= 1e-6:
            return
        if source is not None and source in storage_buses:
            storage = True
            key = (panel, carrier, source)
            if key not in energy_seen:
                energy = store_energy.get(source, 0.)
                energy_seen.add(key)
            represented.add(source)
        rows.append((panel, carrier, power, energy, storage))

    links = n.links
    eligible = ~links.carrier.str.contains(EXCLUDE, na=False)
    ports = sorted(int(c[3:]) for c in links.columns if re.fullmatch(r"bus\d+", c) and c != "bus0")
    link_nom = nominal(links, "p_nom")
    forward = operating_bound(n, "p_max_pu").gt(0)
    reverse = operating_bound(n, "p_min_pu").lt(0)
    for panel, carriers in PANELS.items():
        selected = local[buses.loc[local, "carrier"].isin(carriers)]
        for name, row in n.generators.loc[n.generators.bus.isin(selected)].iterrows():
            if not EXCLUDE.search(row.carrier) and row.get("sign", 1.) > 0:
                add(panel, row.carrier, nominal(n.generators.loc[[name]], "p_nom").at[name])
        for name, row in n.storage_units.loc[n.storage_units.bus.isin(selected)].iterrows():
            if not EXCLUDE.search(row.carrier):
                power = nominal(n.storage_units.loc[[name]], "p_nom").at[name]
                add(panel, row.carrier, power, energy=power * row.max_hours, storage=True)

        # A forward Link supplies bus1/bus2/... only at positive efficiency.
        # Transfers inside a sector and interconnectors are not local production.
        for port in ports:
            attribute = "efficiency" if port == 1 else f"efficiency{port}"
            names = links.index[eligible & links[f"bus{port}"].isin(selected)
                                & ~links.bus0.isin(selected) & forward]
            if names.empty:
                continue
            efficiencies = mean_efficiency(n, names, attribute)
            for name in names[efficiencies.gt(0)]:
                row = links.loc[name]
                # Fuel-consuming synthesis with recovered heat is generation,
                # not storage discharge, even when the input is a hydrogen bus.
                discharge = re.search(r"discharger|^V2G$|fuel cell", row.carrier, re.I)
                add(panel, row.carrier, link_nom.at[name] * efficiencies.at[name],
                    source=row.bus0 if discharge else None)

        # Reverse-flow heat pumps: bus0 supplies heat, bus1 consumes electricity.
        if panel != "Electricity":
            names = links.index[eligible & links.bus0.isin(selected) & reverse
                                & links.carrier.str.contains("heat pump", case=False, na=False)]
            for name in names:
                add(panel, links.at[name, "carrier"], link_nom.at[name])

    frame = pd.DataFrame(rows, columns=COLUMNS)
    if not frame.empty:
        frame = frame.groupby(["panel", "carrier"], as_index=False).agg(
            power_MW=("power_MW", "sum"), energy_MWh=("energy_MWh", "sum"), storage=("storage", "max"))
    # e.g. EV batteries exist in networks without a V2G export Link. Keep their
    # installed energy visible without inventing a discharge-power bar.
    unpaired = stores.loc[stores.bus.isin(local) & stores.bus.isin(storage_buses)
                          & ~stores.bus.isin(represented), ["bus", "carrier"]].copy()
    unpaired["energy_MWh"] = nominal(stores, "e_nom").reindex(unpaired.index)
    unpaired = unpaired.loc[unpaired.energy_MWh > 1e-6]
    return frame, unpaired


def carrier_colors(network_colors):
    """One colour per exact carrier, shared across every network figure."""
    result = {}
    for colors in network_colors:
        for carrier, value in colors.items():
            if value and pd.notna(value):
                result.setdefault(carrier, value)
    return result


def color_for(carrier, colors):
    if carrier in colors:
        return colors[carrier]
    # Stable fallback even if a carrier is missing from another base network.
    index = int(hashlib.sha256(carrier.encode()).hexdigest()[:8], 16)
    return FALLBACK_COLORS[index % len(FALLBACK_COLORS)]


def carrier_label(carrier):
    name = HEAT_PREFIX.sub("", carrier)
    return CARRIER_LABELS.get(name, name[:1].upper() + name[1:])


def panel_limits(tables):
    """Y-axis limits per variant and panel: shared between variants of the same year
    (2035 with/without V2G stay comparable), separate between years."""
    limits = {}
    for variant in tables:
        same_year = [t for v, t in tables.items() if v.split("_")[0] == variant.split("_")[0]]
        powers = pd.concat(same_year).groupby("panel").power_MW.max()
        limits[variant] = {p: max(.01, powers.get(p, 0.) / 1000 * 1.28) for p in PANELS}
    return limits


def energy_label(mwh):
    gwh = mwh / 1000
    return f"{gwh:.1f} GWh" if gwh >= .1 else f"{gwh:.3g} GWh"


def draw_figure(table, unpaired, title, colors, limits, min_mw=.1):
    fig, axes = plt.subplots(2, 2, figsize=(18, 12), layout="constrained")
    fig.suptitle(title, fontsize=19, fontweight="bold")
    for ax, (panel, _) in zip(axes.flat, PANELS.items()):
        data = table.loc[table.panel.eq(panel) & table.power_MW.ge(min_mw)].sort_values(
            ["power_MW", "carrier"], ascending=[False, True])
        bars = ax.bar(range(len(data)), data.power_MW / 1000,
                      color=[color_for(c, colors) for c in data.carrier],
                      edgecolor="#555555", linewidth=.7)
        for bar, row in zip(bars, data.itertuples()):
            label = f"{row.power_MW / 1000:.2f}" if row.power_MW >= 5 else "<0.01"
            if row.storage:
                bar.set_hatch("///")
                label += "\n" + energy_label(row.energy_MWh)
            ax.annotate(label, (bar.get_x() + bar.get_width()/2, bar.get_height()),
                        xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=9)
        ax.set_title(panel, fontsize=13)
        ax.set_ylabel("Capacity [GW$_{el}$]" if panel == "Electricity" else "Capacity [GW$_{th}$]")
        ax.set_xticks(range(len(data)), [carrier_label(c) for c in data.carrier],
                      rotation=45, ha="right", rotation_mode="anchor", fontsize=11)
        ax.set_ylim(0, limits[panel])
        ax.grid(axis="y", alpha=.25)
        ax.set_axisbelow(True)
        if data.empty:
            ax.text(.5, .5, "No installed capacity", transform=ax.transAxes, ha="center", color="#666666")
    notes = ["Bars: installed output capacity; hatched bars: storage discharge power + stored energy.",
             f"Bars below {min_mw:g} MW omitted (all capacities retained in CSV). Conversion efficiency: weighted mean where time-varying."]
    if not unpaired.empty:
        energies = unpaired.groupby("carrier").energy_MWh.sum()
        notes.append("Storage without plotted discharge power: " + "; ".join(
            f"{carrier}: {energy_label(energy)}" for carrier, energy in energies.items()))
    # Reserve the footer through the layout engine rather than overlaying labels.
    fig.get_layout_engine().set(rect=(0, .075 + .015 * (len(notes) - 2), 1, .925 - .015 * (len(notes) - 2)))
    fig.text(.02, .015, "\n".join(notes), fontsize=9, color="#555555", va="bottom")
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configs", nargs="*", default=["config/config.disruption_common.yaml"])
    parser.add_argument("--variant", action="append", help="Limit to a variant (repeatable); default: all")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--min-mw", type=float, default=.1, help="Hide numerical near-zero bars below this MW (default: 0.1); CSV keeps all")
    args = parser.parse_args(argv)
    if not np.isfinite(args.min_mw) or args.min_mw <= 0:
        parser.error("--min-mw must be positive and finite")
    cfg = load_config(args.configs)["disruption"]
    plotting = cfg.get("plotting", {})
    region = plotting.get("region", cfg.get("region", "DK0 0AC"))
    label = plotting.get("region_label", "DK2")
    variants = {str(k): v for k, v in cfg["variants"].items()}
    selected = args.variant or list(variants)
    if any(v not in variants for v in selected) or len(set(selected)) != len(selected):
        raise ValueError(f"Unknown or duplicate variants: {selected}")
    paths = {v: Path(variants[v]["base_network"]) for v in selected}
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing base networks: " + ", ".join(missing))
    directory = args.out_dir or Path(cfg["output_root"]) / "base_cases" / "plots" / "capacities"
    directory.mkdir(parents=True, exist_ok=True)
    tables, extras, palettes = {}, {}, []
    for variant, path in paths.items():
        logging.info("Reading %s: %s", variant, path)
        n = pypsa.Network(path)
        tables[variant], extras[variant] = collect_capacities(n, region)
        palettes.append(n.carriers.get("color", pd.Series(dtype=str)).to_dict())
        del n  # hold only aggregate tables, not all full-year networks
    colors = carrier_colors(palettes)
    limits = panel_limits(tables)
    safe_label = re.sub(r"[^\w-]+", "_", label)
    for variant, table in tables.items():
        stem = directory / f"base_capacities_{safe_label}_{variant}"
        table.to_csv(stem.with_suffix(".csv"), index=False)
        extras[variant].to_csv(directory / f"base_storage_unpaired_{safe_label}_{variant}.csv", index=False)
        title = f"{label} (East DK) — {VARIANT_LABELS.get(variant, variant)}" if label == "DK2" else f"{label} — {VARIANT_LABELS.get(variant, variant)}"
        fig = draw_figure(table, extras[variant], title, colors, limits[variant], args.min_mw)
        for suffix in ("png", "svg"):
            path = stem.with_suffix("." + suffix)
            fig.savefig(path, dpi=200, bbox_inches="tight")
            print(f"wrote {path}")
        plt.close(fig)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
