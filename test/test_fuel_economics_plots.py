"""Fuel profit keeps all nine cuts; the fuel price-setter keeps the baseline and -100 % cuts."""
from types import SimpleNamespace

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from scripts import plot_generator_profit as profit
from scripts import plot_price_setter as setter


@pytest.mark.parametrize("module", [profit, setter])
def test_2025_reference_weather_all_fuel_cases(tmp_path, monkeypatch, module):
    cases = [f"{fuel}_{pct}pct" for fuel in ("gas", "oil", "biomass") for pct in (33, 66, 100)]
    reference = "2013-2014"
    index = pd.date_range("2014-01-01", periods=3, freq="h")
    paths = {case: tmp_path / f"{case}.nc" for case in [module.BASE, *cases]}
    for case, path in paths.items():
        if case != "biomass_66pct":
            path.touch()
    cfg = dict(campaign="fuel", output_root=str(tmp_path), default_variant="2035_w_V2G",
               default_weather_year=reference, weather_years={reference: {}, "1965-1966": {}},
               variants={"2025": {}, "2035_w_V2G": {}}, plotting={})
    loaded, rendered = [], []

    def cells(config):
        assert list(config["weather_years"]) == [reference]
        for variant in config["variants"]:
            for hours in (24, 720, 2160):
                yield dict(variant=variant, year=reference, hours=hours, start=index[0], end=index[2], paths=paths)

    def network(path):
        loaded.append(path)
        return SimpleNamespace(path=path, snapshots=index)

    monkeypatch.setattr(module, "load_config", lambda paths: {"disruption": cfg})
    monkeypatch.setattr(module, "event_cells", cells)
    monkeypatch.setattr(module.pypsa, "Network", network)
    monkeypatch.setattr(module, "shedding_price_threshold", lambda n: (300., "Gas turbines"))
    if module is profit:
        def economics(n, region, window, scarcity):
            assert window == (index[0], index[-1] + pd.Timedelta(hours=1))  # whole year
            value = 100000 if n.path.stem == module.BASE else 110000
            return pd.DataFrame(dict(profit=[value], capacity_MW=[100.], capex=[250000.]),
                                index=["Gas turbines"]), 0, 0
        monkeypatch.setattr(module, "economics", economics)
    else:
        monkeypatch.setattr(module, "build_colors", lambda n: {})
        def setters(n, region, window):
            assert window[0] == index[0]
            return {side: pd.DataFrame(dict(price=[50., 70.], setter=["Gas turbines"] * 2,
                                            price_match=[True] * 2, strict_setter=["Gas turbines"] * 2),
                                      index=index[:2]) for side in module.SIDES}
        def panels(data, selected, labels, colors, title, *args, **kwargs):
            assert labels[module.BASE] == "no fuel cut"
            rendered.append(tuple(selected))
            return plt.figure(figsize=(2, 1))
        monkeypatch.setattr(module, "price_setters", setters)
        monkeypatch.setattr(module, "plot_panels", panels)
    module.main(variant="2025", reference_year=True)
    directory = tmp_path / "fuel/plots" / ("generator_profit" if module is profit else "price_setter")
    name = "generator_profit_DK2_2025.csv" if module is profit else "price_setter_DK2_hourly.csv"
    results = pd.read_csv(directory / name)
    assert set(results.variant.astype(str)) == {"2025"}
    assert set(results.weather_year) == {reference}
    assert set(results.duration_hours) == {720, 2160}
    full_cuts = [c for c in cases if c.endswith("_100pct")]
    if module is profit:
        assert len(loaded) == 18  # nine existing files x two selected durations
        assert set(results.case) == set(cases) - {"biomass_66pct"}
    else:   # price-setter: only no fuel cut and the -100 % cuts are loaded and drawn
        assert len(loaded) == 8   # four files x two selected durations
        assert set(results.case) == {module.BASE, *full_cuts}
    if module is profit:
        assert results.delta_keur_per_MW.eq(.1).all()
        assert results.base_net_keur_per_MW.eq(-1.5).all()  # after 2.5 k€/MW of capex
        assert results.net_keur_per_MW.eq(-1.4).all()
        assert len(list(directory.glob("*.png"))) == 2
    else:
        assert set(results.bus) == {"AC", "LV"}
        assert rendered.count(tuple([module.BASE, *full_cuts])) == 4
        for focus in ("gas_100pct", "oil_100pct", "biomass_100pct"):
            assert rendered.count((module.BASE, focus)) == 2
        assert not list(directory.glob("*all_years*"))
        assert len(list(directory.glob("*.png"))) == 10


def test_v2g_pays_for_the_electricity_it_sells_back(monkeypatch):
    region, lv, ev = "DK0 0AC", "DK0 0AC low voltage", "DK0 0AC EV battery"
    index = pd.date_range("2014-01-01", periods=2, freq="h")
    n = profit.pypsa.Network(snapshots=index)
    n.add("Bus", [region, lv, ev])
    n.add("Link", "charger", bus0=lv, bus1=ev, carrier="BEV charger", p_nom=100, efficiency=0.9)
    n.add("Link", "V2G", bus0=ev, bus1=lv, carrier="V2G", p_nom=100, efficiency=0.9)
    n.links["p_nom_opt"] = 100.
    n.links_t.p0 = pd.DataFrame({"charger": [100., 0.], "V2G": [0., 45.]}, index=index)
    n.links_t.p1 = pd.DataFrame({"charger": [-90., 0.], "V2G": [0., -40.5]}, index=index)
    prices = pd.DataFrame({region: [30., 100.], lv: [30., 100.], ev: [0., 0.]}, index=index)
    none = pd.Series(False, index=index)
    monkeypatch.setattr(profit, "normal_prices", lambda *a: (prices, none, pd.DataFrame(index=index), []))
    monkeypatch.setattr(profit, "link_flows", lambda *a: {})
    df, _, _ = profit.economics(n, region, (index[0], index[-1]), 300.)
    # sells 40.5 MWh at 100; charging cost 3000 EUR for 90 MWh stored, half of it sold back
    assert df.profit["EV discharging (V2G)"] == pytest.approx(4050 - 1500)
