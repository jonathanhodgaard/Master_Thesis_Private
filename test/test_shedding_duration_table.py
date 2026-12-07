"""Event prices must retain scarcity hours and use each duration's baseline window."""
from types import SimpleNamespace

import matplotlib.pyplot as plt
import pandas as pd
import pytest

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
    plot.main()
    directory = tmp_path / "interconnector/plots/shedding_table"
    result = pd.read_csv(directory / "shedding_duration_table_DK2.csv")
    baseline = result[result.case == plot.BASE].set_index("duration_hours")
    assert baseline.at[1, "mean_price_EUR_per_MWh"] == 10
    assert baseline.at[2, "mean_price_EUR_per_MWh"] == pytest.approx(6663.3)
    assert loaded.count(base) == 1
    assert result[result.case == "de"].ens_MWh.isna().all()
    assert len(list(directory.glob("*.png"))) == 2
    assert len(list(directory.glob("*.svg"))) == 2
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
