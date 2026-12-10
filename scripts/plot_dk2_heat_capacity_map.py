# SPDX-License-Identifier: MIT
"""Where is DK2's heating capacity? Map of the district-heating units in the ENS register.

Standalone (not part of the Snakemake workflow). Reads only the source snapshots in
data/danish_capacity_sources/ and a NUTS3 shape file for the coastline; changes nothing.

Why: the model has one DK2 urban-central heat bus, so it implicitly lets a CHP in
Copenhagen deliver heat to every district-heating customer in DK2. Physically heat only
moves inside one district-heating network (`fv_net`). These maps show how the capacity is
actually split over separate networks.

Units kept: the same DK2 units that prepare_danish_heat_capacities.py passes to the model
(its filters and classification functions are imported, not copied): in operation at end
2025, on a district-heating network (fv_net), heat capacity > 0, and - for fuel-fired
units - a fuel the model has a carrier for (bio-oil boilers and excess heat are dropped,
as in the model). The script stops if the total differs from
data/existing_infrastructure/existing_chp_heat_capacities.csv (DK2 rows).
Location: postcode centroid from postcode_coordinates.csv (the register has no
coordinates). A postcode missing from the cache takes the nearest cached postcode number
in the same thousand (printed). CHP = a fuel-fired unit with electric capacity > 0.

Figures (written to --out-dir, default results/plots/dk2_heat_capacity_map/):
  dk2_heat_capacity_networks.png  one bubble per district-heating network, at the
      capacity-weighted centre of its units; area = heat capacity, filled part = CHP heat
      capacity. Right panel: each network's share of DK2 heat capacity.
  dk2_heat_capacity_plants.png    one dot per plant (vaerk_id), area = heat capacity,
      colour = technology group with the most capacity at that plant.
  dk2_heat_capacity_networks.csv  the per-network numbers behind the first figure.
  dk2_heat_capacity_tech_pies.png the 10 largest networks as pies (area = heat capacity)
      split by model technology (8 groups: biomass/gas/waste CHP, gas/oil/biomass-waste boiler, electric,
      solar thermal), labelled with the network's installed heat capacity in GW.
  dk2_heat_capacity_tech_table.png MW per network x technology for the 30 largest networks,
      plus the rest and the DK2 total.
  dk2_heat_capacity_network_technologies.csv the full network x technology table.

Usage:
  python scripts/plot_dk2_heat_capacity_map.py [--shapes PATH] [--out-dir DIR]
"""

import argparse
import re
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_danish_heat_capacities as prep  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "danish_capacity_sources"
MODEL_CSV = ROOT / "data" / "existing_infrastructure" / "existing_chp_heat_capacities.csv"
DEFAULT_SHAPES = ROOT / "resources" / "sector_rolling_2025_DK_SE" / "nuts3_shapes.geojson"
DK2_NUTS3 = ["DK011", "DK012", "DK013", "DK014", "DK021", "DK022"]
BORNHOLM = "DK014"
SHAPES = None  # NUTS3 shapes, set in main()

# categorical slots 1-4 of the reference palette (light mode), fixed order
C_CHP, C_BOILER, C_ELEC, C_OTHER = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, TEXT2, LAND, COAST = "#191919", "#666666", "#f2f2f2", "#bdbdbd"

# model technologies (folded to 8) -> categorical slots 1-8 in fixed order; pie wedges
# follow this order so neighbouring wedges are neighbouring palette slots
TECHS = {
    "Biomass CHP": "#257de0",
    "Gas CHP": "#f47230",
    "Waste CHP": "#00b894",
    "Gas boiler": "#f2a600",
    "Oil boiler": "#ee7fac",
    "Biomass / waste boiler": "#008a17",
    "Electric (resistive heater, heat pump)": "#6a4ce2",
    "Solar thermal": "#ec4647",
}

GROUPS = {  # technology group -> colour, legend order
    "CHP": C_CHP,
    "Fuel boiler (heat only)": C_BOILER,
    "Electric boiler / heat pump": C_ELEC,
    "Solar thermal": C_OTHER,
}


def load_units():
    """DK2 units exactly as prepare_danish_heat_capacities.main selects them for the model."""
    df = pd.read_csv(SRC / "ENS_power_plant_register.csv", sep=";", decimal=",",
                     encoding="utf-8-sig")
    df["idriftdato"] = pd.to_datetime(df["idriftdato"], errors="coerce")
    df["skrotdato"] = pd.to_datetime(df["skrotdato"], errors="coerce")
    for col in ("elkapacitet_MW", "varmekapacitet_MW"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    active = ((df["idriftdato"].isna() | (df["idriftdato"] <= prep.END_2025))
              & (df["skrotdato"].isna() | (df["skrotdato"] > prep.END_2025))
              & (df["Hovedbrændselsgruppe"] != "Ej i drift i 2025"))
    on_net = df["fv_net"].notna() & df["fv_net"].astype(str).str.strip().ne("")
    df["vaerk_postnr"] = prep.normalize_postcode(df["vaerk_postnr"])
    df = df[active & on_net & df["vaerk_postnr"].notna()].copy()
    df = df[df["vaerk_postnr"].map(prep.postcode_to_zone) == "DK2"]
    df = df[df["varmekapacitet_MW"].fillna(0) > 0].copy()
    df["postcode"] = df["vaerk_postnr"].astype(int)

    fuel = df["Hovedbrændselsgruppe"].str.strip().str.lower()
    tech = df["anlaegstype_navn"].str.strip().str.lower()
    electric = [prep.classify_electric_heat(f, t) is not None for f, t in zip(fuel, tech)]
    solar = [prep.classify_solar_thermal(f, t) is not None for f, t in zip(fuel, tech)]
    df["group"] = np.select(
        [electric, solar, df["elkapacitet_MW"].fillna(0) > 0],
        ["Electric boiler / heat pump", "Solar thermal", "CHP"],
        "Fuel boiler (heat only)")
    # the model drops conventional units whose fuel has no carrier (bio-oil, excess heat)
    conventional = df["group"].isin(["CHP", "Fuel boiler (heat only)"])
    no_carrier = conventional & fuel.map(prep.FUELTYPE_MAPPING).isna()
    print(f"left out like the model (fuel without a carrier): {no_carrier.sum()} units, "
          f"{df.loc[no_carrier, 'varmekapacitet_MW'].sum():.1f} MW "
          f"({', '.join(sorted(fuel[no_carrier].unique()))})")
    df = df[~no_carrier].copy()

    # model technology, folded to 8 groups (TECHS)
    fuel, tech = fuel[df.index], tech[df.index]
    carrier = fuel.map(prep.FUELTYPE_MAPPING).map(prep.CARRIER_MAPPING).replace("biogas", "solid biomass")
    df["tech"] = np.select(
        [df["group"] == "Electric boiler / heat pump",
         df["group"] == "Solar thermal",
         (df["group"] == "CHP") & (carrier == "solid biomass"),
         (df["group"] == "CHP") & (carrier == "gas"),
         (df["group"] == "CHP") & (carrier == "waste"),
         carrier == "gas",
         carrier == "oil",
         carrier.isin(["solid biomass", "waste"])],
        ["Electric (resistive heater, heat pump)", "Solar thermal", "Biomass CHP", "Gas CHP",
         "Waste CHP", "Gas boiler", "Oil boiler", "Biomass / waste boiler"],
        "unclassified")
    if (df["tech"] == "unclassified").any():
        raise ValueError("units without a model technology:\n"
                         + df.loc[df.tech == "unclassified", ["anlaeg_navn", "Hovedbrændselsgruppe"]].to_string())
    by_tech = df.groupby("tech")["varmekapacitet_MW"].sum()
    print("by technology (MW):", by_tech.round(1).to_dict())

    model = pd.read_csv(MODEL_CSV)
    model_total = model.loc[model.node == "DK2", "heating_capacity"].sum()
    total = df["varmekapacitet_MW"].sum()
    print(f"DK2 heat capacity: map {total:.1f} MW, model input {model_total:.1f} MW")
    if abs(total - model_total) > 0.5:
        raise ValueError(f"map total {total:.1f} MW differs from {MODEL_CSV.name} "
                         f"({model_total:.1f} MW); the selection is out of step with the model")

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
    df["network"] = df["fv_net_navn"]
    return df


def summarise_networks(df):
    df = df.copy()
    df["chp_MW"] = df["varmekapacitet_MW"].where(df["group"] == "CHP", 0)
    df["wlon"] = df["lon"] * df["varmekapacitet_MW"]
    df["wlat"] = df["lat"] * df["varmekapacitet_MW"]
    net = df.groupby("network").agg(heat_MW=("varmekapacitet_MW", "sum"),
                                    chp_heat_MW=("chp_MW", "sum"),
                                    wlon=("wlon", "sum"), wlat=("wlat", "sum"),
                                    units=("varmekapacitet_MW", "size"),
                                    plants=("vaerk_id", "nunique"))
    net["lon"] = net.pop("wlon") / net["heat_MW"]
    net["lat"] = net.pop("wlat") / net["heat_MW"]
    net["share"] = net["heat_MW"] / net["heat_MW"].sum()
    return net.sort_values("heat_MW", ascending=False)


def draw_base(ax, xmax=13.15, inset=(0.79, 0.36, 0.2, 0.2)):
    """Draw DK2 (Bornholm as an inset in the sea east of Møn); return the inset axes."""
    dk2 = SHAPES[SHAPES["index"].isin(DK2_NUTS3)]
    aspect = 1 / np.cos(np.radians(55.5))
    dk2[dk2["index"] != BORNHOLM].plot(ax=ax, color=LAND, edgecolor=COAST, linewidth=0.5)
    ax.set_axis_off()
    ax.set_xlim(10.85, xmax)
    ax.set_ylim(54.53, 56.2)
    ax.set_aspect(aspect)
    born = ax.inset_axes(inset)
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
        a.scatter(r.lon, r.lat, s=r.heat_MW * SIZE_PER_MW, facecolor=C_BOILER,
                  alpha=0.55, edgecolor="white", linewidth=1.0, zorder=3)
        if r.chp_heat_MW > 0:
            a.scatter(r.lon, r.lat, s=r.chp_heat_MW * SIZE_PER_MW, facecolor=C_CHP, alpha=0.9,
                      edgecolor="white", linewidth=1.0, zorder=4)

    top = net.head(8)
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
    ], loc="upper left", frameon=False, fontsize=8)

    # share bar: top networks + the rest
    n_top = 12
    shown = net.head(n_top)
    rest_net = net.iloc[n_top:]
    rows = [(short(k), r.chp_heat_MW, r.heat_MW - r.chp_heat_MW) for k, r in shown.iterrows()]
    rows.append((f"{len(rest_net)} other networks", rest_net.chp_heat_MW.sum(),
                 rest_net.heat_MW.sum() - rest_net.chp_heat_MW.sum()))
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

    n_net = len(net)
    fig.suptitle(f"DK2 heating capacity sits in {n_net} separate district-heating networks "
                 f"({total:,.0f} MW in total)", x=0.02, ha="left", fontsize=13, color=TEXT)
    fig.text(0.02, 0.925, "ENS power plant register (2025): the units in the model's DK2 heat capacity. Bubble at the "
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
    fig.text(0.02, 0.925, "ENS power plant register (2025): the units in the model's DK2 heat capacity, placed at their "
             "postcode centre (plants sharing a postcode are spread slightly).",
             fontsize=8.5, color=TEXT2)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def tech_table(df):
    """MW per network (rows, largest first) and model technology (columns, TECHS order)."""
    t = df.pivot_table(index="network", columns="tech", values="varmekapacitet_MW",
                       aggfunc="sum", fill_value=0.0).reindex(columns=list(TECHS), fill_value=0.0)
    t["Total"] = t.sum(axis=1)
    return t.sort_values("Total", ascending=False)


def place_pies(pies, cos0):
    """Push overlapping pies apart (largest stays put); positions in lon*cos0 / lat space."""
    pos = {k: np.array([p["lon"] * cos0, p["lat"]]) for k, p in pies.items()}
    order = sorted(pies, key=lambda k: -pies[k]["r"])
    for _ in range(200):
        moved = False
        for i, a in enumerate(order):
            for b in order[i + 1:]:  # b is smaller: b moves
                d = pos[b] - pos[a]
                dist = np.hypot(*d)
                need = pies[a]["r"] + pies[b]["r"] + 0.012
                if dist < need:
                    pos[b] = pos[a] + (d / dist if dist > 1e-9 else np.array([1.0, 0.0])) * need
                    moved = True
        if not moved:
            break
    return {k: (v[0] / cos0, v[1]) for k, v in pos.items()}


PIE_R_GW = 0.14             # pie radius (degrees of latitude) at 1 GW; area is proportional to GW
PIE_XMAX = 14.1             # east edge of the pie map, leaves sea for the largest pie
PIE_BIG_POS = (13.5, 55.3)  # lon, lat of the largest pie's centre
PIE_BORNHOLM = (0.72, 0.05, 0.2, 0.2)  # Bornholm inset, axes fraction


def plot_tech_pies(df, out, n=10):
    table = tech_table(df)
    top = table.head(n)
    centres = df.assign(wlon=df.lon * df.varmekapacitet_MW, wlat=df.lat * df.varmekapacitet_MW) \
        .groupby("network")[["wlon", "wlat", "varmekapacitet_MW"]].sum()
    lat0 = 55.5
    cos0 = np.cos(np.radians(lat0))

    fig = plt.figure(figsize=(12, 8.5))
    ax = fig.add_axes([0.0, 0.0, 0.98, 0.9])
    born = draw_base(ax, xmax=PIE_XMAX, inset=PIE_BORNHOLM)
    fig.canvas.draw()

    # pie area = heat capacity, one scale for all (radius in lat degrees)
    def radius(mw):
        return PIE_R_GW * np.sqrt(mw / 1e3)

    pies = {}
    for name, row in top.iterrows():
        lon = centres.at[name, "wlon"] / centres.at[name, "varmekapacitet_MW"]
        lat = centres.at[name, "wlat"] / centres.at[name, "varmekapacitet_MW"]
        if lon > 14:  # Bornholm: move the point to where it sits in the inset
            disp = born.transData.transform((lon, lat))
            lon, lat = ax.transData.inverted().transform(disp)
        pies[name] = dict(lon=lon, lat=lat, r=radius(row["Total"]))
    # the largest pie (Copenhagen) would cover the island: it goes in the sea, with a leader
    big = top.index[0]
    placed = place_pies({k: v for k, v in pies.items() if k != big}, cos0)
    placed[big] = PIE_BIG_POS

    labels, pie_axes = [], []
    for name, p in pies.items():
        x, y = placed[name]
        if np.hypot((x - p["lon"]) * cos0, y - p["lat"]) > 1e-3:  # moved: leader line
            ax.plot([p["lon"], x], [p["lat"], y], color=TEXT2, lw=0.7, zorder=4)
        ax.scatter(p["lon"], p["lat"], s=10, color=TEXT, zorder=6)
        r = p["r"]
        # square in display units: lon extent 2r/cos0, lat extent 2r
        pa = ax.inset_axes([x - r / cos0, y - r, 2 * r / cos0, 2 * r], transform=ax.transData, zorder=5)
        vals = top.loc[name, list(TECHS)]
        vals = vals[vals > 0]
        pa.pie(vals.values, colors=[TECHS[t] for t in vals.index], startangle=90, counterclock=False,
               wedgeprops=dict(edgecolor="white", linewidth=1.0))
        pa.set_xlim(-1, 1)  # pie() leaves a 25 % margin; without it the radius is exactly r
        pa.set_ylim(-1, 1)
        pa.set_aspect("equal")
        pa.set_axis_off()
        pie_axes.append(pa)
        label = f"{short(name)}\n{top.at[name, 'Total'] / 1e3:.2f} GW"
        labels.append((name, x, y, r, label))

    leg = ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in TECHS.values()],
                    labels=list(TECHS), title="Model technology (heat capacity)", title_fontsize=12,
                    loc="upper left", bbox_to_anchor=(13.03, 56.16), bbox_transform=ax.transData,
                    borderaxespad=0, alignment="left", frameon=False, fontsize=12)
    # labels: first of right / left / below / above that hits no pie, label or the legend
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    taken = [leg.get_window_extent(rend)] + [pa.get_window_extent(rend) for pa in pie_axes]
    dx, dy = ax.transData.transform((pies[big]["lon"], pies[big]["lat"]))
    taken.append(Bbox.from_bounds(dx - 15, dy - 15, 30, 30))  # Copenhagen's location dot
    def overlap_area(a, b):
        w = min(a.x1, b.x1) - max(a.x0, b.x0)
        h = min(a.y1, b.y1) - max(a.y0, b.y0)
        return max(w, 0) * max(h, 0)

    for name, x, y, r, label in labels:  # largest network first
        d = r / np.sqrt(2)  # diagonal anchor on the pie edge
        candidates = (((x + r / cos0, y), (4, 0), "left", "center"),
                      ((x - r / cos0, y), (-4, 0), "right", "center"),
                      ((x, y - r), (0, -3), "center", "top"),
                      ((x, y + r), (0, 3), "center", "bottom"),
                      ((x + d / cos0, y + d), (3, 3), "left", "bottom"),
                      ((x - d / cos0, y + d), (-3, 3), "right", "bottom"),
                      ((x + d / cos0, y - d), (3, -3), "left", "top"),
                      ((x - d / cos0, y - d), (-3, -3), "right", "top"))
        own = 1 + list(pies).index(name)  # this pie's own box in `taken`
        best = None
        for anchor, off, ha, va in candidates:
            t = ax.annotate(label, anchor, xytext=off, textcoords="offset points", fontsize=11,
                            color=TEXT, ha=ha, va=va, zorder=7)
            box = t.get_window_extent(rend)
            cost = sum(overlap_area(box, b) for i, b in enumerate(taken) if i != own)
            if best is None or cost < best[0]:
                if best is not None:
                    best[1].remove()
                best = (cost, t, box)
            else:
                t.remove()
            if cost == 0:
                break
        taken.append(best[2])

    shown = top.Total.sum() / table.Total.sum()
    n_bio = int((table["Biomass CHP"] > 0).sum())
    fig.suptitle(f"Technology mix of the {n} largest district-heating networks in DK2",
                 x=0.02, ha="left", fontsize=13, color=TEXT)
    fig.text(0.02, 0.925,
             f"Share of each network's heat capacity by technology (pie area = "
             f"installed heat capacity). The {n} networks hold {shown:.0%} of the "
             f"{table.Total.sum() / 1e3:.2f} GW in the model.\n"
             f"Black dot = network location (Copenhagen's pie is moved out to sea; others only where they overlap). Only {n_bio} of "
             f"{len(table)} networks have biomass CHP.",
             fontsize=8.5, color=TEXT2, va="top")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def plot_tech_table(df, out, n=30):
    from matplotlib.colors import LinearSegmentedColormap, LogNorm

    table = tech_table(df)
    rest = table.iloc[n:]
    t = table.head(n).copy()
    t.index = [short(i) for i in t.index]
    t.loc[f"{len(rest)} other networks"] = rest.sum()
    t.loc["DK2 total (model)"] = table.sum()
    cols = list(TECHS)
    vals = t[cols].to_numpy()

    cmap = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"])
    norm = LogNorm(vmin=1, vmax=t.loc[t.index[:-2], cols].to_numpy().max())
    fig, ax = plt.subplots(figsize=(11, 0.3 * len(t) + 2.2))
    shown = np.where(vals > 0, vals, np.nan)
    body = shown.copy()
    body[-2:] = np.nan  # summary rows drawn grey, not on the colour scale
    ax.imshow(body, cmap=cmap, norm=norm, aspect="auto")
    grey = np.full(vals.shape, np.nan)
    grey[-2:] = 1  # summary rows
    ax.imshow(grey, cmap="Greys", vmin=0, vmax=8, aspect="auto")
    for i in range(len(t)):
        for j, c in enumerate(cols):
            v = vals[i, j]
            dark = i < len(t) - 2 and v > 0 and norm(v) > 0.55
            ax.text(j, i, f"{v:,.0f}" if v >= 0.5 else ("<1" if v > 0 else "–"),
                    ha="center", va="center", fontsize=7.5, color="white" if dark else TEXT)
        ax.text(len(cols) - 0.4, i, f"{t['Total'].iloc[i]:,.0f}", ha="left", va="center",
                fontsize=7.5, color=TEXT, fontweight="bold")
    ax.text(len(cols) - 0.4, -0.9, "Total", ha="left", va="center", fontsize=8, color=TEXT,
            fontweight="bold")
    heads = [c.replace(" / ", " /\n").replace(" (resistive heater, heat pump)", "\n(resistive heater,\nheat pump)")
             .replace(" thermal", "\nthermal").replace(" CHP", "\nCHP").replace(" boiler", "\nboiler")
             for c in cols]
    ax.set_xticks(range(len(cols)), heads, fontsize=8, color=TEXT)
    ax.xaxis.tick_top()
    labels = list(t.index)
    ax.set_yticks(range(len(t)), labels, fontsize=8, color=TEXT)
    for lab, name in zip(ax.get_yticklabels(), labels):
        if name in t.index[:-2] and t.at[name, "Biomass CHP"] == 0:
            lab.set_fontweight("bold")
    ax.axhline(len(t) - 2.5, color=TEXT2, lw=0.8)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlim(-0.5, len(cols) + 0.4)
    ax.set_title(f"Heat capacity (MW) per district-heating network and model technology – "
                 f"DK2, {n} largest of {len(table)} networks", fontsize=11, color=TEXT,
                 loc="left", pad=40)
    fig.text(0.01, 0.005, "Bold network = no biomass CHP on that network. Colour scale is "
             "logarithmic; – = none. ENS power plant register (2025), units as in the model input.",
             fontsize=8, color=TEXT2)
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
    print(net.head(15)[["heat_MW", "chp_heat_MW", "share", "units", "plants"]]
          .round(3).to_string())
    plot_networks(net, args.out_dir / "dk2_heat_capacity_networks.png")
    plot_plants(df, args.out_dir / "dk2_heat_capacity_plants.png")
    tech_table(df).to_csv(args.out_dir / "dk2_heat_capacity_network_technologies.csv",
                          float_format="%.2f")
    plot_tech_pies(df, args.out_dir / "dk2_heat_capacity_tech_pies.png")
    plot_tech_table(df, args.out_dir / "dk2_heat_capacity_tech_table.png")


if __name__ == "__main__":
    main()
