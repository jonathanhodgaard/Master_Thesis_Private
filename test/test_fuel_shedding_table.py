"""Fuel tables share the four-metric layout, with separate heat/electricity data."""
from types import SimpleNamespace

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from scripts import plot_fuel_shedding_table as plot
from scripts.plot_shedding_duration_table import RED, ZERO


def test_all_fuel_cases_both_network_variants_and_missing_results(tmp_path, monkeypatch):
    variants = ["2025", "2035_w_V2G"]
    years = ["2013-2014", "1965-1966"]
    cases = [f"{fuel}_{pct}pct" for fuel in ("oil", "gas", "biomass") for pct in (33, 66, 100)]
    index = pd.date_range("2014-01-01", periods=3, freq="h")
    paths = {}
    for variant in variants:
        for year in years:
            for case in [plot.BASE, *cases]:
                path = tmp_path / f"{variant}_{year}_{case}.nc"
                if case != "biomass_100pct":
                    path.touch()
                paths[variant, year, case] = path
    cells = [dict(variant=v, year=y, hours=h, start=start, end=end,
                  paths={c: paths[v, y, c] for c in [plot.BASE, *cases]})
             for v in variants for y in years
             for h, start, end in [(1, index[0], index[1]), (2, index[1], index[2]+pd.Timedelta(hours=1))]]
    cfg = {"campaign": "fuel", "variants": {v: {} for v in variants},
           "default_weather_year": years[0], "weather_years": {y: {} for y in years},
           "output_root": str(tmp_path / "results"), "plotting": {}}
    loaded = []

    def network(path):
        loaded.append(path)
        return SimpleNamespace(path=path, snapshot_weightings=SimpleNamespace(
            generators=pd.Series([1, 2, 1], index=index)))

    def profiles(n, region, noise, price_bus):
        heat_ens = 70 if "gas_100pct" in n.path.name else 0
        return {
            "electricity": (dict(ens_MWh=0, peak_MW=0, shedding_hours=0),
                            pd.Series([10, 10000, -10], index=index)),
            "district_heat": (dict(ens_MWh=heat_ens, peak_MW=50 if heat_ens else 0,
                                    shedding_hours=3 if heat_ens else 0),
                              pd.Series([20, 80, 40], index=index))}

    monkeypatch.setattr(plot, "load_config", lambda paths: {"disruption": cfg})
    monkeypatch.setattr(plot, "event_cells", lambda config: iter(cells))
    monkeypatch.setattr(plot.pypsa, "Network", network)
    monkeypatch.setattr(plot, "network_results", profiles)
    plot.main()
    directory = tmp_path / "results/fuel/plots/shedding_table"
    table = pd.read_csv(directory / "fuel_shedding_table_DK2.csv")
    assert set(table.case) == {plot.BASE, *cases}
    assert len(table) == 160
    assert set(table.variant.astype(str)) == set(variants)
    assert len(list(directory.glob("fuel_shedding_table_*.png"))) == 8
    assert len(list(directory.glob("fuel_shedding_weather_table_*.png"))) == 8
    assert len(list(directory.glob("*.svg"))) == 16
    for variant in variants:
        for year in years:
            assert loaded.count(paths[variant, year, plot.BASE]) == 1
    baseline = table[table.case.eq(plot.BASE) & table.variant.astype(str).eq("2025") & table.weather_year.eq(years[0])]
    power = baseline[baseline.kind.eq("electricity")].set_index("duration_hours")
    heat = baseline[baseline.kind.eq("district_heat")].set_index("duration_hours")
    assert power.at[1, "mean_price_EUR_per_MWh"] == 10
    assert power.at[2, "mean_price_EUR_per_MWh"] == pytest.approx(6663.3)
    assert heat.at[1, "mean_price_EUR_per_MWh"] == 20
    assert heat.at[2, "mean_price_EUR_per_MWh"] == pytest.approx(66.7)
    assert table[table.case.eq("biomass_100pct")].ens_MWh.isna().all()
    assert table[table.kind.eq("electricity") & table.ens_MWh.notna()].ens_MWh.eq(0).all()
    heat = table[table.kind.eq("district_heat") & table.variant.astype(str).eq("2025") & table.weather_year.eq(years[0])]
    gas = heat[heat.case.eq("gas_100pct")]
    assert gas.ens_MWh.eq(70).all() and gas.peak_MW.eq(50).all() and gas.shedding_hours.eq(3).all()
    fig = plot.table_plot(heat.set_index(["case", "duration_hours"]), [plot.BASE, *cases], [1, 2], {})
    ax = fig.axes[0]
    assert not ax.get_title() and not fig.texts
    assert all(t.get_fontweight() == "normal" for t in ax.texts)
    assert all(len(t.get_text().splitlines()) == 3 for t in ax.texts if t.get_text() != "not solved")
    assert ax.patches[0].get_facecolor() == matplotlib_rgba(ZERO)
    assert ax.patches[12].get_facecolor() == matplotlib_rgba(RED)  # gas -100%, first duration
    plt.close(fig)


def matplotlib_rgba(color):
    from matplotlib.colors import to_rgba
    return to_rgba(color)
