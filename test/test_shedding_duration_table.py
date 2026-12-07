"""Event prices must retain scarcity hours and use each duration's baseline window."""
from types import SimpleNamespace

import matplotlib.pyplot as plt
import pandas as pd
import pytest
import pypsa

from scripts import plot_shedding_duration_table as plot


def test_event_price_is_duration_weighted_and_keeps_scarcity_and_negative_prices():
    index = pd.date_range("2014-01-01", periods=4, freq="h")
    prices = pd.Series([999999, -20, 20000, 999999], index=index)
    weights = pd.Series([1, 2, 1, 1], index=index)
    result = plot.event_mean_price(prices, weights, index[1], index[3])
    assert result == pytest.approx((-20 * 2 + 20000) / 3)
    prices.iloc[2] = float("nan")
    assert pd.isna(plot.event_mean_price(prices, weights, index[1], index[3]))
    assert pd.isna(plot.event_mean_price(prices, weights, index[0], index[0]))


def test_cached_baseline_prices_follow_each_event_window(tmp_path, monkeypatch):
    index = pd.date_range("2014-01-01", periods=4, freq="h")
    base, outage, missing = [tmp_path / name for name in ("base.nc", "se.nc", "de.nc")]
    base.touch()
    outage.touch()
    cfg = {"campaign": "interconnector", "default_weather_year": "2013-2014",
           "weather_years": {"2013-2014": {}}, "output_root": str(tmp_path),
           "plotting": {"shedding_table": {"focus_case": "se"}}}
    cells = [{"variant": "2025", "year": "2013-2014", "hours": hours,
              "start": start, "end": end,
              "paths": {plot.BASE: base, "se": outage, "de": missing}}
             for hours, start, end in [(1, index[0], index[1]), (2, index[1], index[3])]]
    loaded = []

    def network(path):
        loaded.append(path)
        return SimpleNamespace(
            snapshots=index, path=path,
            buses_t=SimpleNamespace(marginal_price=pd.DataFrame(
                {"DK0 0AC": [10, 10000, -10, 200]}, index=index)),
            snapshot_weightings=SimpleNamespace(generators=pd.Series([1, 2, 1, 1], index=index)))

    monkeypatch.setattr(plot, "load_config", lambda paths: {"disruption": cfg})
    monkeypatch.setattr(plot, "event_cells", lambda config: iter(cells))
    monkeypatch.setattr(plot.pypsa, "Network", network)
    monkeypatch.setattr(plot, "shedding", lambda n, region, noise:
                        (0, 0, 0) if n.path == base else (125, 100, 2))
    def profiles(n, region, noise, price_bus):
        values = plot.shedding(n, region, noise)
        heat_values = (0, 0, 0) if n.path == base else (70, 50, 3)
        return {kind: (dict(zip(("ens_MWh", "peak_MW", "shedding_hours"), metrics)), prices)
                for kind, metrics, prices in [
                    ("electricity", values, n.buses_t.marginal_price[price_bus]),
                    ("district_heat", heat_values, pd.Series([20, 80, 40, 120], index=index))]}
    monkeypatch.setattr(plot, "network_results", profiles)
    plot.main()
    directory = tmp_path / "interconnector/plots/shedding_table"
    result = pd.read_csv(directory / "shedding_duration_table_DK2.csv")
    baseline = result[result.case == plot.BASE].set_index("duration_hours")
    assert baseline.at[1, "mean_price_EUR_per_MWh"] == 10
    assert baseline.at[2, "mean_price_EUR_per_MWh"] == pytest.approx(6663.3)
    assert loaded.count(base) == 1
    assert result[result.case == "de"].ens_MWh.isna().all()
    heat = pd.read_csv(directory / "shedding_duration_table_DK2_district_heat.csv")
    heat_base = heat[heat.case == plot.BASE].set_index("duration_hours")
    assert heat_base.at[1, "mean_price_EUR_per_MWh"] == 20
    assert heat_base.at[2, "mean_price_EUR_per_MWh"] == pytest.approx(66.7)
    assert heat[heat.case == "se"].ens_MWh.eq(70).all()
    assert heat[heat.case == "se"].peak_MW.eq(50).all()
    assert heat[heat.case == "se"].shedding_hours.eq(3).all()
    assert heat[heat.case == "de"].ens_MWh.isna().all()
    assert len(list(directory.glob("*.png"))) == 4
    assert len(list(directory.glob("*.svg"))) == 4
    fig = plot.table_plot(result.set_index(["case", "duration_hours"]),
                          [plot.BASE, "se", "de"], [1, 2], {})
    ax = fig.axes[0]
    assert not ax.get_title()
    assert not fig.texts
    assert all(text.get_fontweight() == "normal" for text in ax.texts)
    assert all(len(text.get_text().splitlines()) == 4
               for text in ax.texts if text.get_text() != "not solved")
    assert any(patch.get_hatch() for patch in ax.patches)
    plt.close(fig)


def test_real_heat_profiles_exclude_rural_and_keep_scarcity_and_zero_demand_hours():
    n = pypsa.Network()
    region = "DK0 0AC"
    index = pd.date_range("2014-01-01", periods=3, freq="h")
    n.set_snapshots(index)
    n.snapshot_weightings.loc[:, "generators"] = [1, 2, 1]
    for bus, carrier in [(region, "AC"), ("h1", "urban central heat"),
                         ("h2", "urban central heat"), ("r", "rural heat")]:
        n.add("Bus", bus, carrier=carrier, location=region)
    for name, bus, demand in [("power", region, [10, 20, 30]), ("a", "h1", [5, 10, 0]),
                              ("b", "h2", [15, 30, 0]), ("home", "r", [1000]*3)]:
        n.add("Load", name, bus=bus, p_set=demand)
    n.loads_t.p = n.get_switchable_as_dense("Load", "p_set").copy()
    for name, bus, carrier in [("e", region, "load-shedding-electricity"),
                               ("a", "h1", "load-shedding-heat"),
                               ("b", "h2", "load-shedding-heat"),
                               ("r", "r", "load-shedding-heat")]:
        n.add("Generator", name, bus=bus, carrier=carrier, p_nom=2000)
    n.generators_t.p = pd.DataFrame({"e": [1, 2, 0], "a": [0, 4, 0],
                                     "b": [0, 1, 0], "r": [1000]*3}, index=index)
    n.buses_t.marginal_price = pd.DataFrame({region: [-10, 100, 200],
        "h1": [10, 10000, float("nan")], "h2": [30, 30000, float("nan")], "r": [99999]*3}, index=index)
    profiles = plot.network_results(n, region, .1, region)
    metrics, prices = profiles["district_heat"]
    assert metrics == dict(ens_MWh=10, peak_MW=5, shedding_hours=1)
    assert len(prices) == 2  # zero-demand third hour is not treated as missing pricing
    assert plot.event_mean_price(prices, n.snapshot_weightings.generators, index[0], index[-1] + pd.Timedelta(hours=1)) == pytest.approx(16675)
    assert profiles["electricity"][0]["ens_MWh"] == 5
    n.buses_t.marginal_price.loc[index[1], "h2"] = float("nan")
    prices = plot.network_results(n, region, .1, region)["district_heat"][1]
    assert pd.isna(plot.event_mean_price(prices, n.snapshot_weightings.generators, index[0], index[-1]))
