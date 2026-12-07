"""Fuel spread compares networks without mixing their weather-year ranges."""
import matplotlib.pyplot as plt
import pandas as pd
import pytest

from scripts import plot_fuel_duration_comparison as plot

VARIANTS = ["2025", "2035_wo_V2G", "2035_w_V2G"]
YEARS = ["2013-2014", "1965-1966", "1968-1969", "1988-1989", "2019-2020"]


def sample():
    rows = []
    for kind in plot.KINDS:
        for j, variant in enumerate(VARIANTS):
            for k, year in enumerate(YEARS):
                for case in [plot.BASE, "gas_33pct", "gas_100pct"]:
                    for hours in (24, 2160):
                        if variant == VARIANTS[2] and year == YEARS[4] and case != plot.BASE:
                            continue  # unsolved is omitted, not zero
                        value = 0 if case == plot.BASE else j * 100 + k * 10
                        rows.append(dict(variant=variant, weather_year=year, kind=kind,
                                         case=case, duration_hours=hours, ens_MWh=value*1000,
                                         peak_MW=value, shedding_hours=k, path="fixture", network_mtime=1))
    return pd.DataFrame(rows)


@pytest.mark.parametrize("kind", list(plot.KINDS))
@pytest.mark.parametrize("log", [False, True])
def test_network_ranges_zero_and_missing_points(kind, log):
    table = sample()
    fig = plot.comparison_plot(table[table.kind.eq(kind)], kind, VARIANTS, YEARS,
                               [plot.BASE, "gas_100pct"], [24, 2160], log=log)
    base, case = fig.axes[:2]
    assert len(base.collections) == 15  # baseline repeated across durations only once
    assert len(case.collections) == 28  # 30 possible observations, two unsolved
    assert len(case.lines) == 6  # one range per network and duration
    assert [list(line.get_ydata()) for line in case.lines] == [
        [0, 40], [0, 40], [100, 140], [100, 140], [200, 230], [200, 230]]
    assert len({tuple(point.get_offsets()[0]) for point in case.collections}) == 28
    assert all(ax.get_yscale() == "linear" for ax in fig.axes[:2])  # peak always linear
    assert fig.axes[2].get_yscale() == ("symlog" if log else "linear")
    assert len(fig.legends) == 2
    plt.close(fig)


def test_pipeline_shared_cache_all_networks_and_both_kinds(tmp_path, monkeypatch):
    cfg = dict(campaign="fuel", output_root=str(tmp_path), variants={v: {} for v in VARIANTS},
               weather_years={y: {} for y in YEARS}, default_weather_year=YEARS[0], plotting={})
    table = sample()
    calls = []
    monkeypatch.setattr(plot, "load_config", lambda paths: {"disruption": cfg})

    def collect(config, region, noise, cache):
        assert cache == tmp_path / "fuel/plots/duration_spread/fuel_duration_spread_DK2.csv"
        return table

    def render(data, kind, variants, years, cases, durations, labels, log, label):
        assert variants == VARIANTS and years == YEARS and durations == [24, 2160]
        assert set(data.kind) == {kind}
        calls.append((kind, tuple(cases), log))
        return plt.figure(figsize=(2, 1))

    monkeypatch.setattr(plot, "collect", collect)
    monkeypatch.setattr(plot, "comparison_plot", render)
    plot.main()
    directory = tmp_path / "fuel/plots/duration_comparison"
    assert len(calls) == 8  # two kinds x all/focus x symlog/linear
    assert any(cases == (plot.BASE, "gas_100pct") for _, cases, _ in calls)
    assert len(list(directory.glob("*.png"))) == len(list(directory.glob("*.svg"))) == 8
    saved = pd.read_csv(directory / "fuel_duration_comparison_DK2.csv")
    assert len(saved) == len(table)
    assert set(saved.variant.astype(str)) == set(VARIANTS)
    assert set(saved.weather_year) == set(YEARS)
