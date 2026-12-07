"""Case x weather-year tables use the same four metrics for power and central heat."""
from types import SimpleNamespace

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
import pandas as pd
import pytest

from scripts import plot_shedding_table as plot
from scripts import plot_shedding_duration_table as duration


def test_weather_tables_all_variants_both_kinds_and_matching_event_prices(tmp_path, monkeypatch):
    variants = ["2025", "2035_wo_V2G", "2035_w_V2G"]
    years = ["2013-2014", "1965-1966"]
    cases = [plot.BASE, "se", "de", "dk1", "se_de", "se_dk1", "de_dk1", "se_de_dk1"]
    index = pd.date_range("2014-01-01", periods=4, freq="h")
    cells = []
    for variant in variants:
        for year in years:
            paths = {}
            for case in cases:
                path = tmp_path / f"{variant}_{year}_{case}.nc"
                if case != "de":
                    path.touch()
                paths[case] = path
            start, end = (index[0], index[1]) if year == years[0] else (index[1], index[3])
            for hours in (24, 2160):
                cells.append(dict(variant=variant, year=year, hours=hours, start=start, end=end, paths=paths))
    cfg = {"campaign": "interconnector", "output_root": str(tmp_path / "results"),
           "default_weather_year": years[0], "weather_years": {y: {} for y in years},
           "variants": {v: {} for v in variants}, "durations_hours": [24, 2160], "plotting": {}}
    loaded = []

    def network(path):
        loaded.append(path)
        return SimpleNamespace(path=path, snapshot_weightings=SimpleNamespace(
            generators=pd.Series([1, 2, 1, 1], index=index)))

    def profiles(n, region, noise, price_bus):
        background = 196 if "1965-1966" in n.path.name else 0
        isolation = "se_de_dk1" in n.path.name
        ens = background + (2475 if isolation else 0)
        heat_ens = 70 if isolation else 0
        return {kind: (metrics, prices) for kind, metrics, prices in [
            ("electricity", dict(ens_MWh=ens, peak_MW=321 if isolation else (56 if background else 0),
                                  shedding_hours=28 if isolation else (3 if background else 0)),
             pd.Series([10, 10000, -10, 200], index=index)),
            ("district_heat", dict(ens_MWh=heat_ens, peak_MW=50 if isolation else 0,
                                    shedding_hours=3 if isolation else 0),
             pd.Series([20, 80, 40, 120], index=index))]}

    monkeypatch.setattr(plot, "load_config", lambda paths: {"disruption": cfg})
    monkeypatch.setattr(plot, "event_cells", lambda config: iter([
        dict(variant="2025", year=years[0], hours=1, paths={"must_not_read": tmp_path}), *cells]))
    monkeypatch.setattr(plot.pypsa, "Network", network)
    monkeypatch.setattr(duration, "network_results", profiles)
    plot.main()
    directory = tmp_path / "results/interconnector/plots/shedding_table"
    assert len(list(directory.glob("*.png"))) == 12
    assert len(list(directory.glob("*.svg"))) == 12
    assert len(loaded) == 78  # 6 baseline files once; 6 existing outage cases x 6 x 2 durations
    for cell in cells:
        assert loaded.count(cell["paths"][plot.BASE]) == 1
    for name in ("DK2", "DK2_district_heat"):
        assert len(pd.read_csv(directory / f"shedding_table_{name}_24h.csv")) == 48
    electricity = pd.read_csv(directory / "shedding_table_DK2_2160h.csv")
    heat = pd.read_csv(directory / "shedding_table_DK2_district_heat_2160h.csv")
    assert len(electricity) == len(heat) == 48
    assert set(electricity.variant.astype(str)) == set(variants)
    baseline = electricity[electricity.case.eq(plot.BASE) & electricity.variant.astype(str).eq("2025")].set_index("weather_year")
    assert baseline.at[years[0], "mean_price_EUR_per_MWh"] == 10
    assert baseline.at[years[1], "mean_price_EUR_per_MWh"] == pytest.approx(6663.3)
    assert baseline.at[years[1], "ens_MWh"] == 196  # background inadequacy is retained
    assert electricity[electricity.case.eq("de")].ens_MWh.isna().all()
    assert heat[heat.case.eq("se_de_dk1")].ens_MWh.eq(70).all()
    assert heat[heat.case.eq("se_de_dk1")].shedding_hours.eq(3).all()
    base_heat = heat[heat.case.eq(plot.BASE) & heat.variant.astype(str).eq("2025")].set_index("weather_year")
    assert base_heat.at[years[1], "mean_price_EUR_per_MWh"] == pytest.approx(66.7)
    fig = plot.table_plot(electricity[electricity.variant.astype(str).eq("2025")].set_index(["case", "weather_year"]), cases, years)
    ax = fig.axes[0]
    assert ax.patches[0].get_facecolor() == to_rgba(duration.ZERO)
    assert ax.patches[1].get_facecolor() == to_rgba(duration.RED)
    assert not ax.get_title() and not fig.texts
    assert [t.get_text() for t in ax.get_xticklabels()] == [years[0] + " (reference)", years[1]]
    assert all(t.get_fontweight() == "normal" for t in ax.texts)
    assert all(len(t.get_text().splitlines()) == 4 for t in ax.texts if t.get_text() != "not solved")
    assert any(p.get_hatch() for p in ax.patches)
    plt.close(fig)
