# SPDX-License-Identifier: MIT
"""Compare 2025 and both 2035 networks across weather years and outage durations.

Dot views per selected case and demand kind, using cached network summaries:
  weather_dots: rows = weather years; columns = annual ENS (GWh), peak shedding (MW),
                annual shedding hours. Network-coloured/shape-coded dots show absolute
                outcomes. Connect to 2025 only for matching event dates. Default: 90d.
  duration_dots: x = all tested durations; three percentage metrics plus mean price. Network colours,
                 weather-year marker shapes, separate min-max range per network.
                 No lines between durations (stress windows are selected independently).

Shedding metrics cover the WHOLE simulated year, like the existing duration-spread plots.
They are total shortfalls, not baseline-subtracted; no-outage cases can be requested
with --cases base_weather. Zero and missing results remain distinct. Linear scales
are used for the duration figures. Their shedding axes show percentages of each
network/weather year's NO-OUTAGE annual demand, peak demand and simulated hours.
Prices remain in EUR/MWh: duration-weighted event means, with scarcity/negative
prices retained. Heat prices combine only urban-central buses, weighted by their
heat demand within each hour, then averaged over event hours. Zero-demand heat
hours have no aggregate heat price; missing positive-demand prices yield n/a.
Both campaigns include electricity AND urban-central heat, plus a combined 2x4
duration figure (three percentage metrics and mean price for each demand kind).
Absolute paired weather figures retain their original three metrics; --symlog
applies only to those absolute axes. Missing runs
are omitted from spreads and labelled in paired plots, never filled with zero.

Defaults: all configured variants/weather years/durations; isolation for IC, all
three -100% fuel cases for fuel; electricity plus urban-central district heat for BOTH.
plotting.weather_comparison supports cases, focus_hours, duration_hours, symlog.

  python scripts/plot_weather_comparison.py config/config.disruption_common.yaml config/config.interconnector_disruption.yaml
  python scripts/plot_weather_comparison.py config/config.disruption_common.yaml config/config.fuel_disruption.yaml --focus-hours 720 2160

Outputs: {output_root}/{campaign}/plots/weather_comparison/ PNG, SVG and metric CSV.
  duration_dots_<label>_combined_<case>     combined electricity/heat 2x4 figure
  duration_dots_<label>_<kind>_<case>       individual four-panel duration figure
  weather_dots_<label>_<kind>_<case>_<h>h   absolute paired weather-year figure
"""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import pypsa

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.disruption_plot_helpers import CONFIGS, BASE, case_label, load_config, ordered_years, event_cells  # noqa: E402
from scripts.plot_duration_comparison import network  # noqa: E402
from scripts.plot_duration_spread import short_label, LINTHRESH  # noqa: E402
from scripts.plot_fuel_duration_spread import shedding  # noqa: E402
from scripts.outage_helpers import missing_demand, region_balance  # noqa: E402
from scripts.plot_shedding_duration_table import event_mean_price  # noqa: E402

METRICS = [("ens_GWh", "Annual unserved energy (GWh)"),
           ("peak_MW", "Peak shortfall (MW)"),
           ("shedding_hours", "Annual hours with shedding")]
NETWORK_MARKERS = ["o", "D", "s", "^", "v"]
YEAR_MARKERS = ["o", "^", "s", "D", "v", "P", "X", "<", ">"]
PERCENT_METRICS = [("ens_pct", "Annual energy unserved (%)"),
                   ("peak_pct", "Peak shortfall (% of peak demand)"),
                   ("hours_pct", "Hours with shedding (% of year)")]
CACHE_VERSION = 1


def network_profiles(n, region, noise):
    """Annual demand/shortfalls and hourly prices. Heat is urban central ONLY."""
    weights = n.snapshot_weightings.generators
    electrical = missing_demand(region_balance(n, region, "power", noise)).demand_MW
    buses = n.buses.index[(n.buses.location.eq(region) | n.buses.index.to_series().eq(region))
                         & n.buses.carrier.eq("urban central heat")]
    names = n.loads.index[n.loads.bus.isin(buses)]
    demand = n.get_switchable_as_dense("Load", "p_set")[names].mul(-n.loads.loc[names, "sign"])
    by_bus = demand.clip(lower=0).T.groupby(n.loads.loc[names, "bus"]).sum().T.reindex(
        index=n.snapshots, columns=buses, fill_value=0)
    heat = by_bus.sum(axis=1)
    prices = n.buses_t.marginal_price
    electric_price = prices.get(region, pd.Series(index=n.snapshots, dtype=float)).reindex(n.snapshots)
    heat_prices = prices.reindex(index=n.snapshots, columns=buses)
    incomplete = (by_bus.gt(0) & ~np.isfinite(heat_prices)).any(axis=1)
    heat_price = (heat_prices.where(by_bus.gt(0), 0) * by_bus).sum(axis=1) / heat.where(heat.gt(0))
    heat_price = heat_price.mask(incomplete)
    metrics = shedding(n, region, noise)
    result = {}
    for kind, profile, price in [("electricity", electrical, electric_price),
                                 ("district_heat", heat, heat_price)]:
        ens, peak, hours = metrics[kind]
        result[kind] = dict(ens_MWh=ens, peak_MW=peak, shedding_hours=hours,
                            annual_demand_MWh=float((profile * weights).sum()),
                            peak_demand_MW=float(profile.max()), year_hours=len(n.snapshots),
                            prices=price, price_active=(heat.gt(0) if kind == "district_heat"
                                                       else pd.Series(True, index=n.snapshots)))
    return result


def collect_comparison(cfg, region, noise, cache_csv):
    """Load each network once; cache both kinds, prices and denominators per window."""
    old = pd.read_csv(cache_csv, dtype={"network_mtime": "int64"}) if cache_csv.exists() else pd.DataFrame()
    if not old.empty:
        old = old[old.cache_version.eq(CACHE_VERSION) & old.region.eq(region) & old.noise.eq(noise)]
    requests = {}
    for cell in event_cells(cfg):
        for case, path in cell["paths"].items():
            if not path.exists():
                continue
            key = (str(path), path.stat().st_mtime_ns)
            requests.setdefault(key, []).append((cell, case))
    rows = []
    for (path, mtime), uses in requests.items():
        have = old[old.path.eq(path) & old.network_mtime.eq(mtime)] if not old.empty else old
        profiles, weights = None, None
        window_rows = {}
        for cell, case in uses:
            start, end = str(cell["start"]), str(cell["end"])
            if (start, end) not in window_rows:
                cached = have[have.event_start.eq(start) & have.event_end.eq(end)] if not have.empty else have
                if not cached.empty and set(cached.kind) == {"electricity", "district_heat"}:
                    window_rows[start, end] = cached.drop_duplicates("kind").to_dict("records")
                else:
                    if profiles is None:
                        print(f"loading {path}")
                        n = pypsa.Network(path)
                        profiles = network_profiles(n, region, noise)
                        weights = n.snapshot_weightings.generators.copy()
                        del n
                    computed = []
                    for kind, profile in profiles.items():
                        metrics = {k: v for k, v in profile.items() if k not in ("prices", "price_active")}
                        prices = profile["prices"]
                        # No heat service is priced in hours with no heat demand.
                        event_prices = prices.loc[(prices.index >= cell["start"]) & (prices.index < cell["end"])]
                        if kind == "district_heat":
                            # Drop only genuine zero-demand hours, never missing positive-demand prices.
                            active = profile["price_active"].reindex(event_prices.index)
                            event_prices = event_prices[active]
                        mean = event_mean_price(event_prices, weights, cell["start"], cell["end"])
                        computed.append(dict(kind=kind, **metrics, mean_price_EUR_per_MWh=mean))
                    window_rows[start, end] = computed
            for record in window_rows[start, end]:
                rows.append({**record, "variant": str(cell["variant"]), "weather_year": cell["year"],
                             "case": case, "duration_hours": cell["hours"], "event_start": start,
                             "event_end": end, "path": path, "network_mtime": mtime,
                             "region": region, "noise": noise, "cache_version": CACHE_VERSION})
    return pd.DataFrame(rows)


def add_percentages(table):
    keys = ["variant", "weather_year", "duration_hours", "kind"]
    refs = table[table.case.eq(BASE)][keys + ["annual_demand_MWh", "peak_demand_MW", "year_hours"]]
    refs = refs.rename(columns={"annual_demand_MWh": "baseline_annual_demand_MWh",
                                "peak_demand_MW": "baseline_peak_demand_MW", "year_hours": "baseline_year_hours"})
    result = table.merge(refs, on=keys, how="left", validate="many_to_one")
    for target, numerator, denominator in [("ens_pct", "ens_MWh", "baseline_annual_demand_MWh"),
                                            ("peak_pct", "peak_MW", "baseline_peak_demand_MW"),
                                            ("hours_pct", "shedding_hours", "baseline_year_hours")]:
        result[target] = 100 * result[numerator] / result[denominator].where(result[denominator].gt(0))
    return result.assign(ens_GWh=result.ens_MWh / 1000)


def same_window(a, b):
    return (pd.notna(a.event_start) and pd.notna(a.event_end)
            and a.event_start == b.event_start and a.event_end == b.event_end)


def style_axis(ax, metric, symlog, horizontal=False):
    if symlog and metric in LINTHRESH:
        (ax.set_xscale if horizontal else ax.set_yscale)(
            "symlog", linthresh=LINTHRESH[metric], linscale=.5)
    ax.grid(axis="x" if horizontal else "y", color="#e4e8eb", lw=.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def weather_dots(data, variants, years, symlog=False):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, max(3.2, .65 * len(years) + 1.25)), sharey=True)
    fig.set_layout_engine("none")
    fig.subplots_adjust(left=.095, right=.985, top=.86, bottom=.26, wspace=.28)
    offsets = dict(zip(variants, np.linspace(-.2, .2, len(variants)) if len(variants) > 1 else [0]))
    reference = "2025" if "2025" in variants else variants[0]
    mismatch = False
    for ax, (metric, label) in zip(axes, METRICS):
        for i, year in enumerate(years):
            group = data[data.weather_year.eq(year)].set_index("variant")
            ref = group.loc[reference] if reference in group.index else None
            for j, variant in enumerate(variants):
                y, color = i + offsets[variant], network(variant)[1]
                if variant not in group.index or pd.isna(group.loc[variant, metric]):
                    ax.text(.98, y, "not solved", transform=ax.get_yaxis_transform(),
                            ha="right", va="center", fontsize=6.5, color=color)
                    continue
                row = group.loc[variant]
                if variant != reference and ref is not None and pd.notna(ref[metric]):
                    if same_window(row, ref):
                        ax.plot([ref[metric], row[metric]], [i + offsets[reference], y],
                                color="#c7cdd2", lw=1, zorder=1)
                    else:
                        mismatch = True
                ax.scatter(row[metric], y, color=color, marker=NETWORK_MARKERS[j % len(NETWORK_MARKERS)],
                           s=30, zorder=3)
                value = row[metric]
                text = f"{value:,.0f}" if metric != "ens_GWh" else f"{value:.3g}"
                ax.annotate(text, (value, y), xytext=(5, 0), textcoords="offset points",
                            fontsize=7.5, va="center", color=color)
        style_axis(ax, metric, symlog, horizontal=True)
        ax.set_xlabel(label, fontsize=9, labelpad=9)
        ax.set_ylim(len(years) - .55, -.55)
        ax.set_yticks(range(len(years)), years, fontsize=9)
        ax.tick_params(axis="y", length=0)
        high = max(0., data[metric].max()) if data[metric].notna().any() else 0.
        ax.set_xlim(-.04 * (high or 1), max(1, high * 1.35))
        ax.tick_params(axis="x", labelsize=8)
    handles = [Line2D([], [], color=network(v)[1], marker=NETWORK_MARKERS[j % len(NETWORK_MARKERS)],
                      ls="", label=network(v)[0]) for j, v in enumerate(variants)]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.55, .055),
               ncol=len(variants), frameon=False, fontsize=9)
    note = "Absolute whole-year outcomes, including the no-outage background shortfall."
    if mismatch:
        note += " Unmatched event windows: points not connected."
    fig.text(.02, .012, note, fontsize=8, color="#65717b")
    return fig, mismatch


def duration_dots(data, variants, years, durations, symlog=False, axes=None):
    percentages = "ens_pct" in data
    metrics = list(PERCENT_METRICS if percentages else METRICS)
    if "mean_price_EUR_per_MWh" in data:
        heat = set(data.kind) == {"district_heat"}
        metrics.append(("mean_price_EUR_per_MWh", "Mean urban-central heat price (€/MWh)" if heat
                        else "Mean electricity price (€/MWh)"))
    own_figure = axes is None
    if own_figure:
        fig, axes = plt.subplots(1, len(metrics), figsize=(4.3 * len(metrics), 4.7))
        fig.set_layout_engine("none")
        fig.subplots_adjust(left=.055, right=.985, top=.86, bottom=.34, wspace=.35)
    else:
        fig = axes[0].figure
    offset = dict(zip(variants, np.linspace(-.22, .22, len(variants)) if len(variants) > 1 else [0]))
    for ax, (metric, label) in zip(axes, metrics):
        for j, hours in enumerate(durations):
            for variant in variants:
                g = data[data.variant.eq(variant) & data.duration_hours.eq(hours)]
                valid = g[metric].dropna()
                if not len(valid):
                    continue
                x, color = j + offset[variant], network(variant)[1]
                ax.plot([x, x], [valid.min(), valid.max()], color=color, alpha=.25, lw=5, zorder=1)
                for k, year in enumerate(years):
                    row = g[g.weather_year.eq(year)]
                    if row.empty or pd.isna(row.iloc[0][metric]):
                        continue
                    # Deterministic year offsets keep equal-valued observations inspectable.
                    jitter = (k - (len(years) - 1) / 2) * .014
                    ax.scatter(x + jitter, row.iloc[0][metric], color=color,
                               marker=YEAR_MARKERS[k % len(YEAR_MARKERS)], s=26,
                               edgecolor="white", lw=.35, zorder=3)
        style_axis(ax, metric, False if percentages else symlog)
        if metric in {m for m, _ in PERCENT_METRICS}:
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=100))
        ax.set_ylabel(label, fontsize=9)
        ax.set_xticks(range(len(durations)), [short_label(h) for h in durations], fontsize=9)
        ax.set_xlabel("Disruption duration", fontsize=9)
        ax.set_xlim(-.5, len(durations) - .5)
        if metric != "mean_price_EUR_per_MWh" or not data[metric].lt(0).any():
            ax.set_ylim(bottom=0)
        if data[metric].isna().all():
            ax.text(.5, .5, "Not available", transform=ax.transAxes, ha="center", color="#65717b")
    if not own_figure:
        return fig
    duration_legend(fig, variants, years)
    note = ("Shedding: % of each network/weather year's no-outage annual demand, peak demand and simulated hours. Prices: event mean, scarcity included."
            if percentages else "Ranges: weather min–max separately for each network. Absolute whole-year outcomes; event dates vary by duration.")
    fig.text(.02, .015, note, fontsize=8, color="#65717b")
    return fig


def duration_legend(fig, variants, years, network_y=.16, year_y=.075):
    network_handles = [Line2D([], [], color=network(v)[1], marker="o", ls="", label=network(v)[0])
                       for v in variants]
    year_handles = [Line2D([], [], color="#65717b", marker=YEAR_MARKERS[k % len(YEAR_MARKERS)],
                          ls="", label=y) for k, y in enumerate(years)]
    fig.legend(handles=network_handles, loc="lower center", bbox_to_anchor=(.55, network_y),
               ncol=len(variants), frameon=False, fontsize=9)
    fig.legend(handles=year_handles, loc="lower center", bbox_to_anchor=(.55, year_y),
               ncol=min(5, len(years)), frameon=False, fontsize=8)


def combined_duration_dots(data, variants, years, durations):
    fig, axes = plt.subplots(2, 4, figsize=(17.2, 8.3))
    fig.set_layout_engine("none")
    fig.subplots_adjust(left=.055, right=.985, top=.91, bottom=.22, wspace=.35, hspace=.55)
    for row, kind in enumerate(("electricity", "district_heat")):
        duration_dots(data[data.kind.eq(kind)], variants, years, durations, axes=axes[row])
        axes[row, 0].set_title("Electricity" if row == 0 else "Urban-central district heat",
                               loc="left", fontsize=11, pad=12)
    duration_legend(fig, variants, years, .105, .055)
    fig.text(.02, .012, "Shedding: % of matching no-outage annual demand, peak demand and simulated hours. Prices: event means, scarcity included. Ranges: weather min–max per network.",
             fontsize=8, color="#65717b")
    return fig


def save(fig, path):
    for suffix in ("png", "svg"):
        output = path.with_suffix(f".{suffix}")
        fig.savefig(output, dpi=200, bbox_inches="tight")
        print(f"wrote {output}")
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("configs", nargs="*", default=CONFIGS)
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--hours", nargs="+", type=int)
    parser.add_argument("--focus-hours", nargs="+", type=int)
    parser.add_argument("--symlog", action="store_true")
    args = parser.parse_args(argv)
    cfg = load_config(args.configs or CONFIGS)["disruption"]
    campaign = cfg["campaign"]
    if campaign not in ("interconnector", "fuel"):
        raise ValueError("Load an interconnector or fuel campaign config.")
    plotting = cfg.get("plotting", {})
    opts = plotting.get("weather_comparison") or {}
    region, label = plotting.get("region", "DK0 0AC"), plotting.get("region_label", "DK2")
    variants, years = list(map(str, cfg["variants"])), ordered_years(cfg)
    cases = args.cases or opts.get("cases") or (["se_de_dk1"] if campaign == "interconnector"
             else ["gas_100pct", "oil_100pct", "biomass_100pct"])
    focus = args.focus_hours or opts.get("focus_hours", [2160])
    if isinstance(focus, int):
        focus = [focus]
    plots = Path(cfg["output_root"]) / campaign / "plots"
    directory = plots / "weather_comparison"
    directory.mkdir(parents=True, exist_ok=True)
    cache = directory / f"comparison_metrics_cache_{label}.csv"
    table = collect_comparison(cfg, region, float(plotting.get("shed_noise_mw", .1)), cache)
    if table.empty:
        print("nothing solved yet")
        return
    table.to_csv(cache, index=False)
    table = add_percentages(table)
    table.to_csv(directory / f"weather_comparison_{label}.csv", index=False)
    durations = args.hours or opts.get("duration_hours") or sorted(table.duration_hours.unique())
    if isinstance(durations, int):
        durations = [durations]
    for case in cases:
        combined = table[table.case.eq(case)]
        if not combined.empty:
            fig = combined_duration_dots(combined, variants, years, durations)
            fig.suptitle(f"{case_label(case, plotting.get('case_labels'))}, {label}", fontsize=11, y=.98)
            save(fig, directory / f"duration_dots_{label}_combined_{case}.png")
        for kind in table.kind.unique():
            data = table[table.case.eq(case) & table.kind.eq(kind)]
            if data.empty:
                print(f"not solved: {case}, {kind}")
                continue
            title = f"{case_label(case, plotting.get('case_labels'))}, {label} {kind.replace('_', ' ')}"
            fig = duration_dots(data, variants, years, durations)
            fig.suptitle(title, fontsize=11, y=.98)
            save(fig, directory / f"duration_dots_{label}_{kind}_{case}.png")
            for hours in focus:
                selected = data[data.duration_hours.eq(hours)]
                if selected.empty:
                    continue
                fig, mismatch = weather_dots(selected, variants, years, args.symlog or opts.get("symlog", False))
                fig.suptitle(f"{title}, {short_label(hours)}", fontsize=11, y=.98)
                if mismatch:
                    print(f"WARNING: event windows differ across networks for {case}, {hours} h; unmatched dots not connected.")
                save(fig, directory / f"weather_dots_{label}_{kind}_{case}_{hours}h.png")


if __name__ == "__main__":
    main()
