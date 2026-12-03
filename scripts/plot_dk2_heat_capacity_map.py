# SPDX-License-Identifier: MIT
"""Where is DK2's heating capacity? Map of the district-heating units in the ENS register.

Standalone (not part of the Snakemake workflow). Reads only the source snapshots in
data/danish_capacity_sources/ and a NUTS3 shape file for the coastline; changes nothing.

Why: the model has one DK2 urban-central heat bus, so it implicitly lets a CHP in
Copenhagen deliver heat to every district-heating customer in DK2. Physically heat only
moves inside one district-heating network (`fv_net`). These maps show how the capacity is
actually split over separate networks.

Units kept: ENS register rows with
  - postcode <= 4999 (DK2; the same rule as prepare_danish_heat_capacities.postcode_to_zone),
  - heat capacity (varmekapacitet_MW) > 0,
  - no scrap date,
  - main fuel not "Ej i drift i <year>" (not in operation that year).
Location: postcode centroid from postcode_coordinates.csv (the register has no
coordinates). A postcode missing from the cache takes the nearest cached postcode number
in the same thousand (printed). CHP = a unit with electric capacity > 0.

Figures (written to --out-dir, default results/plots/dk2_heat_capacity_map/):
  dk2_heat_capacity_networks.png  one bubble per district-heating network, at the
      capacity-weighted centre of its units; area = heat capacity, filled part = CHP heat
      capacity. Right panel: each network's share of DK2 heat capacity.
  dk2_heat_capacity_plants.png    one dot per plant (vaerk_id), area = heat capacity,
      colour = technology group with the most capacity at that plant.
  dk2_heat_capacity_networks.csv  the per-network numbers behind the first figure.

Usage:
  python scripts/plot_dk2_heat_capacity_map.py [--shapes PATH] [--out-dir DIR]
"""

import argparse
import re
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "danish_capacity_sources"
DEFAULT_SHAPES = ROOT / "resources" / "sector_rolling_2025_DK_SE" / "nuts3_shapes.geojson"
DK2_NUTS3 = ["DK011", "DK012", "DK013", "DK014", "DK021", "DK022"]
BORNHOLM = "DK014"
SHAPES = None  # NUTS3 shapes, set in main()

# categorical slots 1-4 of the reference palette (light mode), fixed order
C_CHP, C_BOILER, C_ELEC, C_OTHER = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, TEXT2, LAND, COAST = "#191919", "#666666", "#f2f2f2", "#bdbdbd"

GROUPS = {  # technology group -> colour, legend order
    "CHP": C_CHP,
    "Fuel boiler (heat only)": C_BOILER,
    "Electric boiler / heat pump": C_ELEC,
    "Solar thermal / excess heat / other": C_OTHER,
}


def load_units():
    df = pd.read_csv(SRC / "ENS_power_plant_register.csv", sep=";", decimal=",",
                     encoding="utf-8-sig")
    df["postcode"] = pd.to_numeric(df["vaerk_postnr"], errors="coerce")
    scrapped = df["skrotdato"].notna() & df["skrotdato"].astype(str).str.strip().ne("")
    not_running = df["Hovedbrændsel"].astype(str).str.startswith("Ej i drift")
    keep = ((df["postcode"] <= 4999) & (df["varmekapacitet_MW"].fillna(0) > 0)
            & ~scrapped & ~not_running)
    print(f"dropped as not in operation: {int((not_running & (df.postcode <= 4999) & (df.varmekapacitet_MW > 0)).sum())} DK2 units")
    df = df[keep].copy()
    df["elkapacitet_MW"] = df["elkapacitet_MW"].fillna(0)

    def group(row):
        if row.elkapacitet_MW > 0:
            return "CHP"
        typ, fuel = str(row.anlaegstype_navn), str(row["Hovedbrændselsgruppe"])
        if typ.startswith("Varmepumpe") or typ == "Elpatron" or fuel in ("elektricitet", "omgivelsesvarme"):
            return "Electric boiler / heat pump"
        if typ in ("Solvarme", "Overskudsvarme") or fuel in ("solenergi", "braendselsfrit"):
            return "Solar thermal / excess heat / other"
        return "Fuel boiler (heat only)"

    df["group"] = df.apply(group, axis=1)

    pc = pd.read_csv(SRC / "postcode_coordinates.csv").set_index("postcode")
    coords = {}
    for p in df["postcode"].dropna().astype(int).unique():
        if p in pc.index:
            coords[p] = pc.loc[p]
        else:
            same = pc.index[(pc.index // 1000) == p // 1000]
            near = same[np.argmin(np.abs(same - p))]
            print(f"postcode {p} not in coordinate cache -> using {near}")
            coords[p] = pc.loc[near]
    xy = pd.DataFrame(coords).T
    df["lon"] = df["postcode"].map(xy["longitude"])
    df["lat"] = df["postcode"].map(xy["latitude"])
    df["network"] = df["fv_net_navn"].where(df["fv_net"].notna(), None)
    return df


def summarise_networks(df):
    df = df.copy()
    df["chp_MW"] = df["varmekapacitet_MW"].where(df["group"] == "CHP", 0)
    df["wlon"] = df["lon"] * df["varmekapacitet_MW"]
    df["wlat"] = df["lat"] * df["varmekapacitet_MW"]
    # units without a network are their own island: one point per plant
    df["key"] = df["network"].fillna("(no network) " + df["anlaeg_navn"].astype(str)
                                     + " " + df["vaerk_id"].astype(str))
    net = df.groupby("key").agg(heat_MW=("varmekapacitet_MW", "sum"),
                                chp_heat_MW=("chp_MW", "sum"),
                                wlon=("wlon", "sum"), wlat=("wlat", "sum"),
                                units=("varmekapacitet_MW", "size"),
                                plants=("vaerk_id", "nunique"),
                                has_network=("network", lambda s: s.notna().any()))
    net["lon"] = net.pop("wlon") / net["heat_MW"]
    net["lat"] = net.pop("wlat") / net["heat_MW"]
    net["share"] = net["heat_MW"] / net["heat_MW"].sum()
    return net.sort_values("heat_MW", ascending=False)


def draw_base(ax):
    """Draw DK2 (Bornholm as an inset in the sea east of Møn); return the inset axes."""
    dk2 = SHAPES[SHAPES["index"].isin(DK2_NUTS3)]
    aspect = 1 / np.cos(np.radians(55.5))
    dk2[dk2["index"] != BORNHOLM].plot(ax=ax, color=LAND, edgecolor=COAST, linewidth=0.5)
    ax.set_axis_off()
    ax.set_xlim(10.85, 13.15)
    ax.set_ylim(54.53, 56.2)
    ax.set_aspect(aspect)
    born = ax.inset_axes([0.79, 0.36, 0.2, 0.2])
    dk2[dk2["index"] == BORNHOLM].plot(ax=born, color=LAND, edgecolor=COAST, linewidth=0.5)
    born.set_xlim(14.65, 15.2)
    born.set_ylim(54.98, 55.32)
    born.set_aspect(aspect)
    born.set_xticks([])
    born.set_yticks([])
    for s in born.spines.values():
        s.set_color(COAST)
    born.text(0.04, 0.95, "Bornholm", transform=born.transAxes, fontsize=8, color=TEXT2, va="top")
    return born


def short(name):
    return re.sub(r"\s*\(.*\)", "", name).replace(" Fjernvarme", "")


SIZE_PER_MW = 1.6  # marker area (pt^2) per MW


def size_legend(ax, values, title):
    handles = [plt.scatter([], [], s=v * SIZE_PER_MW, facecolor="none", edgecolor=TEXT2, linewidth=0.8)
               for v in values]
    return ax.legend(handles, [f"{v:,} MW" for v in values], title=title, loc="lower right",
                     frameon=False, labelspacing=2.2, borderpad=1.2, fontsize=8,
                     title_fontsize=8, scatterpoints=1, handletextpad=1.5)


def place(ax, born_ax, lon, lat):
    """Return the axes a point belongs on (Bornholm inset or main map)."""
    return born_ax if lon > 14 else ax


def plot_networks(net, out):
    fig = plt.figure(figsize=(13, 7.5))
    ax = fig.add_axes([0.0, 0.03, 0.6, 0.88])
    bar = fig.add_axes([0.73, 0.1, 0.25, 0.78])
    born = draw_base(ax)

    order = net.sort_values("heat_MW")  # small on top
    for name, r in order.iterrows():
        a = place(ax, born, r.lon, r.lat)
        edge = TEXT2 if r.has_network else "#9c9c9c"
        a.scatter(r.lon, r.lat, s=r.heat_MW * SIZE_PER_MW, facecolor=C_BOILER if r.has_network else "#cfcfcf",
                  alpha=0.55, edgecolor="white", linewidth=1.0, zorder=3)
        if r.chp_heat_MW > 0:
            a.scatter(r.lon, r.lat, s=r.chp_heat_MW * SIZE_PER_MW, facecolor=C_CHP, alpha=0.9,
                      edgecolor="white", linewidth=1.0, zorder=4)

    top = net[net.has_network].head(8)
    for name, r in top.iterrows():
        a = place(ax, born, r.lon, r.lat)
        rad = np.sqrt(r.heat_MW * SIZE_PER_MW / np.pi)
        a.annotate(f"{short(name)}\n{r.heat_MW:,.0f} MW",
                   (r.lon, r.lat), xytext=(rad + 3, 0), textcoords="offset points",
                   fontsize=8, color=TEXT, va="center", zorder=5)

    leg1 = size_legend(ax, [50, 250, 1000], "Heat capacity of network")
    ax.add_artist(leg1)
    ax.legend(handles=[
        Line2D([], [], marker="o", ls="", markersize=9, markerfacecolor=C_CHP, markeredgecolor="white", label="CHP heat capacity"),
        Line2D([], [], marker="o", ls="", markersize=9, markerfacecolor=C_BOILER, alpha=0.55, markeredgecolor="white", label="Heat-only capacity"),
        Line2D([], [], marker="o", ls="", markersize=9, markerfacecolor="#cfcfcf", markeredgecolor="white", label="Unit not on a network"),
    ], loc="upper left", frameon=False, fontsize=8)

    # share bar: top networks + the rest
    n_top = 12
    shown = net[net.has_network].head(n_top)
    rest_net = net[net.has_network].iloc[n_top:]
    no_net = net[~net.has_network]
    rows = [(short(k), r.chp_heat_MW, r.heat_MW - r.chp_heat_MW) for k, r in shown.iterrows()]
    rows.append((f"{len(rest_net)} other networks", rest_net.chp_heat_MW.sum(),
                 rest_net.heat_MW.sum() - rest_net.chp_heat_MW.sum()))
    rows.append((f"{no_net.units.sum()} units not on a network", no_net.chp_heat_MW.sum(),
                 no_net.heat_MW.sum() - no_net.chp_heat_MW.sum()))
    total = net.heat_MW.sum()
    labels = [r[0] for r in rows][::-1]
    chp = np.array([r[1] for r in rows][::-1])
    rest = np.array([r[2] for r in rows][::-1])
    y = np.arange(len(rows))
    bar.barh(y, chp, color=C_CHP, height=0.7, edgecolor="white", linewidth=1)
    bar.barh(y, rest, left=chp, color=C_BOILER, height=0.7, edgecolor="white", linewidth=1)
    for yi, c, h in zip(y, chp, rest):
        bar.text(c + h + total * 0.008, yi, f"{(c + h) / total:.0%}", va="center", fontsize=8, color=TEXT)
    bar.set_yticks(y, labels, fontsize=8, color=TEXT)
    bar.set_xlabel("Heat capacity (MW)", fontsize=8, color=TEXT2)
    bar.tick_params(axis="x", labelsize=8, colors=TEXT2)
    bar.tick_params(axis="y", length=0)
    for s in ("top", "right", "left"):
        bar.spines[s].set_visible(False)
    bar.spines["bottom"].set_color(COAST)
    bar.grid(axis="x", color="#e6e6e6", linewidth=0.6)
    bar.set_axisbelow(True)
    bar.set_xlim(0, (chp + rest).max() * 1.15)
    bar.set_title("Share of DK2 heat capacity", fontsize=10, color=TEXT, loc="left")
    bar.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=C_CHP), plt.Rectangle((0, 0), 1, 1, color=C_BOILER)],
               labels=["CHP", "Heat only"], loc="lower right", frameon=False, fontsize=8)

    n_net = int(net.has_network.sum())
    fig.suptitle(f"DK2 heating capacity sits in {n_net} separate district-heating networks "
                 f"({total:,.0f} MW in total)", x=0.02, ha="left", fontsize=13, color=TEXT)
    fig.text(0.02, 0.925, "ENS power plant register (2025), units in operation. Bubble at the "
             "capacity-weighted centre of each network's postcodes. The model treats all of "
             "it as one DK2 heat bus.", fontsize=8.5, color=TEXT2)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def plot_plants(df, out):
    df = df.copy()
    plant = df.groupby("vaerk_id").agg(heat_MW=("varmekapacitet_MW", "sum"),
                                       lon=("lon", "first"), lat=("lat", "first"))
    by_group = df.pivot_table(index="vaerk_id", columns="group", values="varmekapacitet_MW",
                              aggfunc="sum", fill_value=0)
    plant["group"] = by_group.idxmax(axis=1)
    # several plants can share a postcode: jitter them slightly so they stay visible
    rng = np.random.default_rng(0)
    dup = plant.duplicated(["lon", "lat"], keep=False)
    plant.loc[dup, "lon"] += rng.normal(0, 0.012, dup.sum())
    plant.loc[dup, "lat"] += rng.normal(0, 0.007, dup.sum())

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_axes([0.0, 0.0, 1.0, 0.9])
    born = draw_base(ax)
    for _, r in plant.sort_values("heat_MW", ascending=False).iterrows():
        a = place(ax, born, r.lon, r.lat)
        a.scatter(r.lon, r.lat, s=max(r.heat_MW, 2) * SIZE_PER_MW, facecolor=GROUPS[r.group],
                  alpha=0.8, edgecolor="white", linewidth=0.8, zorder=3)
    leg = size_legend(ax, [10, 100, 500], "Heat capacity of plant")
    ax.add_artist(leg)
    cap = df.groupby("group").varmekapacitet_MW.sum()
    ax.legend(handles=[Line2D([], [], marker="o", ls="", markersize=9, markerfacecolor=c,
                              markeredgecolor="white", label=f"{g} ({cap.get(g, 0):,.0f} MW)")
                       for g, c in GROUPS.items()],
              title="Largest technology at the plant (DK2 total)", title_fontsize=8,
              loc="upper left", frameon=False, fontsize=8)
    fig.suptitle(f"DK2 heat plants: {len(plant)} plants, {plant.heat_MW.sum():,.0f} MW heat capacity",
                 x=0.02, ha="left", fontsize=13, color=TEXT)
    fig.text(0.02, 0.925, "ENS power plant register (2025), units in operation, placed at their "
             "postcode centre (plants sharing a postcode are spread slightly).",
             fontsize=8.5, color=TEXT2)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--shapes", type=Path, default=DEFAULT_SHAPES,
                   help="NUTS3 shapes geojson containing the Danish NUTS3 regions")
    p.add_argument("--out-dir", type=Path, default=ROOT / "results" / "plots" / "dk2_heat_capacity_map")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    global SHAPES
    SHAPES = gpd.read_file(args.shapes)
    df = load_units()
    net = summarise_networks(df)
    net.to_csv(args.out_dir / "dk2_heat_capacity_networks.csv", float_format="%.2f")
    print(net[net.has_network].head(15)[["heat_MW", "chp_heat_MW", "share", "units", "plants"]]
          .round(3).to_string())
    plot_networks(net, args.out_dir / "dk2_heat_capacity_networks.png")
    plot_plants(df, args.out_dir / "dk2_heat_capacity_plants.png")


if __name__ == "__main__":
    main()
