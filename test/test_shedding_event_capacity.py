"""Exact duration limits, including split events, gaps and solved zero-shedding years."""
import numpy as np
import pandas as pd
import pytest

from scripts import plot_shedding_event_capacity as plot


def test_window_minima_match_brute_force_for_random_and_tied_values():
    rng = np.random.default_rng(42)
    for size in range(1, 25):
        for _ in range(10):
            block = rng.integers(1, 100, size=size).astype(float)
            profile = plot.maximum_window_minima(block)
            for window in range(1, size + 1):
                expected = max(min(block[i:i + window]) for i in range(size - window + 1))
                assert profile[window] == expected


def test_capacity_is_minimal_and_interior_cover_can_split_an_event():
    blocks = [np.array([80., 80., 5., 80.])]
    targets = np.arange(5)
    capacity = plot.capacity_requirements(blocks, targets, .1)
    assert capacity == pytest.approx([79.9, 79.9, 4.9, 4.9, 0])
    for target, c in zip(targets, capacity):
        assert plot.residual_metrics(blocks, c, .1)[0] <= target
        if c > 0:
            assert plot.residual_metrics(blocks, c - .001, .1)[0] > target
    assert plot.residual_metrics(blocks, 4.9, .1)[0] == 2  # 4h splits into 2h + 1h
    assert plot.capacity_requirements([], [0, 1, 24], .1).tolist() == [0, 0, 0]
    with pytest.raises(ValueError):
        plot.capacity_requirements(blocks, [-1], .1)
    with pytest.raises(ValueError):
        plot.capacity_requirements(blocks, [1.5], .1)


def test_timestamp_gaps_are_not_consecutive_and_bad_data_is_rejected():
    data = pd.DataFrame({"snapshot": ["2014-01-01 03:00", "2014-01-01 00:00",
                                     "2014-01-01 01:00", "2014-01-01 04:00"],
                         "shed_MW": [20., 10., 10., .01]})
    blocks = plot.consecutive_blocks(data, .1)
    assert [b.tolist() for b in blocks] == [[10., 10.], [20.]]
    assert plot.capacity_requirements(blocks, [0, 1, 2], .1) == pytest.approx([19.9, 9.9, 0])
    with pytest.raises(ValueError):
        plot.consecutive_blocks(pd.concat([data, data.iloc[:1]]), .1)
    data.loc[0, "snapshot"] = "2014-01-01 03:30"
    with pytest.raises(ValueError, match="hourly"):
        plot.consecutive_blocks(data, .1)


@pytest.mark.parametrize("campaign,case", [("interconnector", "se_de_dk1"), ("fuel", "gas_100pct")])
def test_pipeline_includes_solved_zero_year_and_excludes_missing_year(tmp_path, monkeypatch, campaign, case):
    years = ["2013-2014", "1965-1966", "1968-1969"]
    cfg = {"campaign": campaign, "output_root": str(tmp_path), "default_variant": "2025",
           "variants": {"2025": {}}, "default_weather_year": years[0],
           "weather_years": {y: {} for y in years},
           "plotting": {"shedding_event_capacity": {"cases": [case]}}}
    runs = pd.DataFrame([dict(weather_year=y, case=case, duration_hours=2160,
                              path=f"{y}.nc", network_mtime=1) for y in years[:2]])
    hourly = pd.DataFrame([dict(path=f"{years[0]}.nc", network_mtime=1, snapshot=t,
                                shed_MW=value, kind=kind)
                           for kind in ("electricity", "district_heat")
                           for t, value in zip(pd.date_range("2014-01-01", periods=4, freq="h"),
                                               [80., 80., 5., 80.])])
    monkeypatch.setattr(plot, "load_config", lambda paths: {"disruption": cfg})
    monkeypatch.setattr(plot, "collect_electricity", lambda *a: (runs, hourly))
    monkeypatch.setattr(plot, "collect_fuel", lambda *a: (runs, hourly))
    monkeypatch.setattr(plot, "capacity_references", lambda *a: {"2025": (1000., 0, 0)})
    plot.main([])
    directory = tmp_path / campaign / "plots/shedding_event_capacity"
    table = pd.read_csv(directory / "shedding_event_capacity_DK2_2025.csv")
    assert set(table.weather_year) == {years[0], years[1], "all_solved_years"}
    assert table[table.weather_year.eq(years[1])].minimum_capacity_MW.eq(0).all()
    assert table.solved_weather_years.eq(2).all()
    assert table.expected_weather_years.eq(3).all()
    assert (table.remaining_longest_hours <= table.target_max_hours).all()
    envelope = table[table.weather_year.eq("all_solved_years") & table.kind.eq("electricity")]
    assert envelope.minimum_capacity_MW.tolist() == pytest.approx([79.9, 79.9, 4.9, 4.9, 0])
    assert envelope.minimum_capacity_pct_of_installed_firm.tolist() == pytest.approx([7.99, 7.99, .49, .49, 0])
    assert len(list(directory.glob("*.png"))) == (2 if campaign == "fuel" else 1)
    assert len(list(directory.glob("*.svg"))) == (2 if campaign == "fuel" else 1)


def test_installed_firm_axis_conversion_and_heat_exclusion():
    table = pd.DataFrame(dict(weather_year=["all_solved_years"] * 2,
                              target_max_hours=[0, 1], minimum_capacity_MW=[600, 0]))
    fig = plot.capacity_plot(table, [], {}, "", "electricity", firm=2000)
    ax = fig.axes[0]
    fig.canvas.draw()
    right = ax.child_axes[0]
    assert right.get_ylim() == pytest.approx(np.array(ax.get_ylim()) * .05)
    assert "100 % = 2,000 MW" in right.get_ylabel()
    ax.set_ylim(0, 1000)
    fig.canvas.draw()
    assert right.get_ylim() == pytest.approx([0, 50])
    plot.plt.close(fig)
    for kind, firm in [("district_heat", 2000), ("electricity", None), ("electricity", 0)]:
        fig = plot.capacity_plot(table, [], {}, "", kind, firm=firm)
        assert not fig.axes[0].child_axes
        plot.plt.close(fig)
