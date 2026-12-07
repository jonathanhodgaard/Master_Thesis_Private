import matplotlib.pyplot as plt
import pandas as pd
import pytest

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
    table = metrics(case)
    if campaign == "fuel":
        table = pd.concat([table.assign(kind=kind) for kind in ("electricity", "district_heat")])
    monkeypatch.setattr(plot, "load_config", lambda paths: {"disruption": cfg})
    monkeypatch.setattr(plot, "collect_power", lambda *a: table)
    monkeypatch.setattr(plot, "collect_fuel", lambda *a: table)
    plot.main(["--cases", case])
    directory = tmp_path / campaign / "plots/weather_comparison"
    count = 4 if campaign == "fuel" else 2
    assert len(list(directory.glob("*.png"))) == count
    assert len(list(directory.glob("*.svg"))) == count
    result = pd.read_csv(directory / "weather_comparison_DK2.csv")
    assert set(result.variant) == set(VARIANTS)
    cache_name = "fuel_duration_spread" if campaign == "fuel" else "duration_spread"
    cached = pd.read_csv(tmp_path / campaign / f"plots/duration_spread/{cache_name}_DK2.csv")
    assert len(cached) == len(table)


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
