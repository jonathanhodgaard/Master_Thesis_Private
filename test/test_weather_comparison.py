import matplotlib.pyplot as plt
import pandas as pd
import pytest
import pypsa
import numpy as np

from scripts import plot_weather_comparison as plot
from scripts import plot_compensation as ic_comp
from scripts import plot_fuel_compensation as fuel_comp


VARIANTS = ["2025", "2035_wo_V2G", "2035_w_V2G"]
YEARS = ["2013-2014", "1965-1966"]


def metrics(case="se_de_dk1"):
    rows = []
    for j, variant in enumerate(VARIANTS):
        for k, year in enumerate(YEARS):
            for hours in (24, 2160):
                value = (10 ** j) * (k + 1)
                rows.append(dict(variant=variant, weather_year=year, case=case,
                                 duration_hours=hours, ens_MWh=value * 1000, ens_GWh=value,
                                 peak_MW=value * 10, shedding_hours=value,
                                 event_start="2013-12-01", event_end="2014-03-01",
                                 path=f"{variant}_{year}_{hours}", network_mtime=1))
    return pd.DataFrame(rows)


def test_ranges_are_per_network_and_missing_pairs_are_not_zero():
    table = metrics()
    fig = plot.duration_dots(table, VARIANTS, YEARS, [24, 2160])
    ax = fig.axes[0]
    assert list(ax.lines[0].get_ydata()) == [1, 2]
    assert list(ax.lines[1].get_ydata()) == [10, 20]
    assert list(ax.lines[2].get_ydata()) == [100, 200]
    plt.close(fig)
    data = table[table.duration_hours.eq(2160)].copy()
    data = data[~(data.variant.eq(VARIANTS[2]) & data.weather_year.eq(YEARS[1]))]
    data.loc[data.variant.eq(VARIANTS[1]), "event_end"] = "2014-02-01"
    fig, unmatched = plot.weather_dots(data, VARIANTS, YEARS)
    assert unmatched
    assert len(fig.axes[0].collections) == 5  # five solved observations; no missing zero
    assert sum(t.get_text() == "not solved" for t in fig.axes[0].texts) == 1
    assert len(fig.axes[0].lines) == 1  # only one matching 2025/future pair
    plt.close(fig)


@pytest.mark.parametrize("campaign,case", [("interconnector", "se_de_dk1"), ("fuel", "gas_100pct")])
def test_both_campaigns_write_dot_views_and_complete_cache(tmp_path, monkeypatch, campaign, case):
    cfg = {"campaign": campaign, "output_root": str(tmp_path),
           "default_weather_year": YEARS[0], "weather_years": {y: {} for y in YEARS},
           "variants": {v: {} for v in VARIANTS}, "plotting": {}}
    table = metrics(case).assign(annual_demand_MWh=100000., peak_demand_MW=1000., year_hours=8760,
                                 mean_price_EUR_per_MWh=75.)
    baseline = table.assign(case=plot.BASE, ens_MWh=0., peak_MW=0., shedding_hours=0)
    table = pd.concat([pd.concat([table, baseline]).assign(kind=kind)
                       for kind in ("electricity", "district_heat")], ignore_index=True)
    monkeypatch.setattr(plot, "load_config", lambda paths: {"disruption": cfg})
    monkeypatch.setattr(plot, "collect_comparison", lambda *a: table)
    plot.main(["--cases", case])
    directory = tmp_path / campaign / "plots/weather_comparison"
    count = 5  # two individual duration figures, two paired figures, one combined figure
    assert len(list(directory.glob("*.png"))) == count
    assert len(list(directory.glob("*.svg"))) == count
    result = pd.read_csv(directory / "weather_comparison_DK2.csv")
    assert set(result.variant) == set(VARIANTS)
    cached = pd.read_csv(directory / "comparison_metrics_cache_DK2.csv")
    assert len(cached) == len(table)
    assert {"electricity", "district_heat"} == set(result.kind)
    assert {"ens_pct", "peak_pct", "hours_pct", "mean_price_EUR_per_MWh"} <= set(result)


def test_percentages_use_matching_baseline_and_duration_axes_stay_linear():
    table = metrics().assign(kind="electricity", annual_demand_MWh=999999.,
                              peak_demand_MW=999999., year_hours=8760,
                              mean_price_EUR_per_MWh=-10.)
    baseline = table.assign(case=plot.BASE, annual_demand_MWh=100000., peak_demand_MW=1000.)
    baseline.loc[baseline.variant.eq("2035_wo_V2G"), "annual_demand_MWh"] = 200000.
    result = plot.add_percentages(pd.concat([table, baseline]))
    selected = result[result.case.ne(plot.BASE)]
    first = selected[selected.variant.eq("2025")].iloc[0]
    assert first.ens_pct == 1
    assert first.peak_pct == 1
    assert first.hours_pct == pytest.approx(100 / 8760)
    future = selected[selected.variant.eq("2035_wo_V2G")].iloc[0]
    assert future.ens_pct == 5
    fig = plot.duration_dots(selected, VARIANTS, YEARS, [24, 2160], symlog=True)
    assert len(fig.axes) == 4
    assert all(ax.get_yscale() == "linear" for ax in fig.axes)
    assert all("%" in ax.yaxis.get_major_formatter()(1) for ax in fig.axes[:3])
    assert fig.axes[3].get_ylim()[0] < -10  # negative prices are visible
    plt.close(fig)


def test_collect_prices_and_heat_metrics_include_scarcity_exclude_rural_and_cache(tmp_path, monkeypatch):
    n = pypsa.Network()
    region = "DK0 0AC"
    snapshots = pd.date_range("2014-01-01", periods=3, freq="h")
    n.set_snapshots(snapshots)
    n.snapshot_weightings.loc[:, "generators"] = [1, 2, 1]
    for bus, carrier in [(region, "AC"), ("h1", "urban central heat"),
                         ("h2", "urban central heat"), ("rural", "rural heat")]:
        n.add("Bus", bus, carrier=carrier, location=region)
    for name, bus, demand in [("power", region, [10, 20, 30]), ("heat1", "h1", [5, 10, 5]),
                              ("heat2", "h2", [15, 30, 15]), ("home", "rural", [1000, 1000, 1000])]:
        n.add("Load", name, bus=bus, p_set=demand)
    n.loads_t.p = n.get_switchable_as_dense("Load", "p_set").copy()
    for name, bus, carrier in [("e", region, "load-shedding-electricity"),
                               ("h", "h1", "load-shedding-heat"), ("r", "rural", "load-shedding-heat")]:
        n.add("Generator", name, bus=bus, carrier=carrier, p_nom=2000)
    n.generators_t.p = pd.DataFrame({"e": [0, 4, 0], "h": [1, 0, 2], "r": [1000]*3}, index=snapshots)
    n.buses_t.marginal_price = pd.DataFrame({region: [-20, 20000, 40], "h1": [10, 100, 30],
                                            "h2": [30, 300, 90], "rural": [99999]*3}, index=snapshots)
    path = tmp_path / "network.nc"
    path.touch()
    cells = [dict(variant="2025", year=YEARS[0], hours=hours, start=snapshots[0], end=snapshots[hours],
                  paths={plot.BASE: path}) for hours in (1, 2)]
    monkeypatch.setattr(plot, "event_cells", lambda cfg: iter(cells))
    loaded = []
    def network(path):
        loaded.append(path)
        return n
    monkeypatch.setattr(plot.pypsa, "Network", network)
    cache = tmp_path / "cache.csv"
    table = plot.collect_comparison({}, region, .1, cache)
    assert len(loaded) == 1
    heat = table[table.kind.eq("district_heat")].set_index("duration_hours")
    power = table[table.kind.eq("electricity")].set_index("duration_hours")
    assert heat.at[2, "ens_MWh"] == 3
    assert heat.at[2, "peak_MW"] == 2
    assert heat.at[2, "annual_demand_MWh"] == 120
    assert heat.at[1, "mean_price_EUR_per_MWh"] == 25
    assert heat.at[2, "mean_price_EUR_per_MWh"] == 175
    assert power.at[2, "annual_demand_MWh"] == 80
    assert power.at[2, "mean_price_EUR_per_MWh"] == pytest.approx((-20 + 40000) / 3)
    table.to_csv(cache, index=False)
    monkeypatch.setattr(plot.pypsa, "Network", lambda *a: pytest.fail("cached network reloaded"))
    cached = plot.collect_comparison({}, region, .1, cache)
    pd.testing.assert_series_equal(table.mean_price_EUR_per_MWh, cached.mean_price_EUR_per_MWh)
    # Missing heat price at a positive-demand bus is unavailable, rather than silently zero.
    n.buses_t.marginal_price.loc[snapshots[1], "h2"] = np.nan
    assert pd.isna(plot.network_profiles(n, region, .1)["district_heat"]["prices"].loc[snapshots[1]])


@pytest.mark.parametrize("module,campaign", [(ic_comp, "interconnector"), (fuel_comp, "fuel")])
@pytest.mark.parametrize("variant", VARIANTS)
def test_compensation_passes_selected_variant_and_uses_separate_outputs(tmp_path, monkeypatch, module, campaign, variant):
    cfg = {"campaign": campaign, "output_root": str(tmp_path), "default_variant": "2025",
           "variants": {v: {} for v in VARIANTS}, "plotting": {}}
    called = []

    def collect(config, selected, *args):
        called.append(selected)
        assert list(config["variants"]) == [variant]
        assert variant in str(args[-1])
        return pd.DataFrame()

    monkeypatch.setattr(module, "load_config", lambda paths: {"disruption": cfg})
    monkeypatch.setattr(module, "collect", collect)
    module.main(variant=variant)
    assert called == [variant]
    with pytest.raises(ValueError, match="Unknown variant"):
        module.main(variant="unknown")
