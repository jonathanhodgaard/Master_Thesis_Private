"""Sector comparisons retain baseline effects, changing demand and event timing."""
import matplotlib.pyplot as plt
import pandas as pd
import pypsa
import pytest

from scripts import plot_sector_comparison as plot
from scripts import plot_sector_fuel_heatmap as heatmap


def energies(path, demand, shed):
    return {"path": path, "start": "2014-01-01 00:00:00", "end": "2014-01-01 02:00:00",
            "sector": "Electricity (all uses)", "demand_MWh": demand, "unserved_MWh": shed}


def test_deltas_use_own_baseline_and_distinguish_missing_from_no_demand():
    runs = pd.DataFrame([
        dict(hours=2, case=plot.BASE, path="base", start="2014-01-01 00:00:00",
             end="2014-01-01 02:00:00", solved=True),
        dict(hours=2, case="se_de_dk1", path="case", start="2014-01-01 00:00:00",
             end="2014-01-01 02:00:00", solved=True),
        dict(hours=2, case="se", path="missing", start="2014-01-01 00:00:00",
             end="2014-01-01 02:00:00", solved=False)])
    energy = pd.DataFrame([energies("base", 100, 8), energies("case", 999, 3)])
    rows = pd.DataFrame(plot.comparison_rows(runs, energy, "2025", "2013-2014"))
    electricity = rows[(rows.case == "se_de_dk1") & (rows.sector == "Electricity (all uses)")].iloc[0]
    assert electricity.additional_unserved_GWh == -.005
    assert electricity.additional_unserved_pct == -5
    assert rows[rows.case == "se"].status.eq("not_solved").all()
    assert rows[(rows.case == "se_de_dk1") & (rows.sector == "Industry")].status.eq("no_demand").all()
    assert "Hydrogen processes" not in set(rows.sector)
    future = pd.DataFrame(plot.comparison_rows(runs, pd.DataFrame([
        energies("base", 200, 8), energies("case", 200, 3)]), "2035_wo_V2G", "2013-2014"))
    assert future[(future.case == "se_de_dk1") & (future.sector == "Electricity (all uses)")].iloc[0].additional_unserved_pct == -2.5


def test_unmatched_windows_do_not_get_connectors(capsys):
    rows = []
    for variant, end, extra in [("2025", "2014-01-02", 1),
                                ("2035_wo_V2G", "2014-01-03", 2)]:
        rows.append(dict(variant=variant, case="se_de_dk1", sector="Electricity (all uses)",
                         baseline_demand_MWh=100, additional_unserved_GWh=extra,
                         additional_unserved_pct=10, status="ok",
                         event_start="2014-01-01", event_end=end))
    fig = plot.dot_plot(pd.DataFrame(rows), ["2025", "2035_wo_V2G"], ["se_de_dk1"])
    assert "not connected" in capsys.readouterr().out
    assert len(fig.axes[0].lines) == 1  # only the vertical zero line
    plt.close(fig)
    rows[1]["event_end"] = rows[0]["event_end"]
    fig = plot.dot_plot(pd.DataFrame(rows), ["2025", "2035_wo_V2G"], ["se_de_dk1"])
    assert len(fig.axes[0].lines) == 2
    plt.close(fig)


@pytest.mark.parametrize("campaign,case", [("fuel", "gas_100pct"), ("interconnector", "se_de_dk1")])
def test_saved_networks_to_both_campaign_figures_and_cache(tmp_path, monkeypatch, campaign, case):
    region = "DK0 0AC"
    snapshots = pd.date_range("2014-01-01", periods=3, freq="h")
    variants = ["2025", "2035_wo_V2G", "2035_w_V2G"]
    years = ["2013-2014", "1965-1966", "1968-1969", "1988-1989", "2019-2020"]
    paths = {}
    for variant in variants:
        for name, shedding in [(plot.BASE, [1, 0, 0]), (case, [0, 3, 0])]:
            n = pypsa.Network()
            n.set_snapshots(snapshots)
            n.snapshot_weightings.loc[:, "generators"] = [1, 2, 1]
            n.add("Bus", region, carrier="AC", location=region)
            n.add("Generator", "shed", bus=region, carrier="load-shedding-electricity",
                  p_nom=10 if variant == "2025" else 20)
            n.generators_t.p = pd.DataFrame({"shed": shedding}, index=snapshots)
            path = tmp_path / f"{variant}_{name}.nc"
            n.export_to_netcdf(path)
            paths[variant, name] = path
    cfg = {"campaign": campaign, "output_root": str(tmp_path / "results"),
           "default_weather_year": "2013-2014", "variants": {v: {} for v in variants},
           "weather_years": {y: {} for y in years},
           "plotting": {"sector_comparison": {"cases": [case], "duration_hours": [2]}}}

    def cells(config):
        for v in config["variants"]:
            for y in config["weather_years"]:
                yield dict(variant=v, year=y, hours=1, start=snapshots[0], end=snapshots[1],
                           paths={plot.BASE: paths[v, plot.BASE], case: tmp_path / "must_not_read.nc"})
                yield dict(variant=v, year=y, hours=2, start=snapshots[0], end=snapshots[2],
                           paths={plot.BASE: paths[v, plot.BASE], case: paths[v, case],
                                  "excluded": tmp_path / "must_not_read.nc"})

    monkeypatch.setattr(heatmap, "event_cells", cells)
    monkeypatch.setattr(plot, "load_config", lambda paths: {"disruption": cfg})
    plot.main([])
    directory = tmp_path / f"results/{campaign}/plots/sector_comparison"
    result = pd.read_csv(directory / "sector_comparison_DK2_2013-2014.csv")
    valid = result[result.status == "ok"].set_index("variant")
    assert valid.at["2025", "additional_unserved_GWh"] == .005
    assert valid.at["2025", "additional_unserved_pct"] == pytest.approx(100 * 5 / 30)
    assert valid.at["2035_wo_V2G", "additional_unserved_pct"] == pytest.approx(100 * 5 / 60)
    assert set(result.case) == {case}
    assert set(result.duration_hours) == {2}
    assert len(list(directory.glob("*.png"))) == 6
    assert len(list(directory.glob("*.svg"))) == 6
    combined = pd.read_csv(directory / "sector_comparison_weather_DK2.csv")
    assert set(combined.weather_year) == set(years)
    assert set(combined.variant.astype(str)) == set(variants)
    assert len(combined[combined.status.eq("ok")]) == 15
    # Cached energies should render without opening any saved network again.
    monkeypatch.setattr(pypsa, "Network", lambda *a, **k: pytest.fail("cached network reloaded"))
    plot.main([])


def test_weather_dots_show_each_year_and_keep_missing_and_no_demand_distinct():
    variants = ["2025", "2035_wo_V2G", "2035_w_V2G"]
    years = ["2013-2014", "1965-1966", "1968-1969", "1988-1989", "2019-2020"]
    rows = [dict(variant=v, weather_year=y, case="se_de_dk1", sector="Electricity (all uses)",
                 baseline_demand_MWh=100, additional_unserved_GWh=0,
                 additional_unserved_pct=0, status="ok") for v in variants for y in years]
    rows[0]["additional_unserved_GWh"] = -1
    rows[1]["status"] = "not_solved"
    rows[2]["status"] = "no_demand"
    fig = plot.weather_dot_plot(pd.DataFrame(rows), variants, ["se_de_dk1"], years)
    ax = fig.axes[0]
    assert len(ax.collections) == 13
    assert len({tuple(c.get_offsets()[0]) for c in ax.collections}) == 13
    assert ax.get_xlim()[0] < -1
    assert len(ax.lines) == 1  # zero reference only; no event-window connections
    texts = " ".join(t.get_text() for t in ax.texts)
    assert "1/5 unavailable" in texts and "1/5 no demand" in texts
    assert len(fig.legends) == 2
    assert [t.get_text() for t in fig.legends[1].get_texts()] == years
    plt.close(fig)


def test_sector_reader_keeps_one_network_and_reads_baseline_once(tmp_path, monkeypatch):
    import weakref

    paths = {name: tmp_path / f"{name}.nc" for name in (plot.BASE, "gas_100pct", "oil_100pct")}
    for path in paths.values():
        path.touch()
    start = pd.Timestamp("2014-01-01")
    cells = [dict(hours=h, start=start, end=start + pd.Timedelta(hours=h), paths=paths)
             for h in (24, 2160)]
    live = weakref.WeakSet()
    loaded = []

    class Network:
        def __init__(self, path):
            assert not live, "a previous network is still resident"
            self.cycle = self  # mimic cycles that ordinary del cannot release
            loaded.append(path)
            live.add(self)

    cfg = dict(variants={"2025": {}}, weather_years={"2013-2014": {}})
    monkeypatch.setattr(heatmap, "event_cells", lambda config: iter(cells))
    monkeypatch.setattr(pypsa, "Network", Network)
    monkeypatch.setattr(heatmap, "sector_energy", lambda *a: pd.DataFrame([
        dict(sector="Electricity (all uses)", demand_MWh=100., unserved_MWh=10.)]))
    runs, energy = heatmap.collect(cfg, "2025", "2013-2014", "DK0 0AC", tmp_path / "cache.csv")
    assert len(loaded) == 3 and loaded.count(str(paths[plot.BASE])) == 1
    assert len(runs) == len(energy) == 6
    assert not live
