"""Both spare-capacity steps select each network and preserve variant-specific files."""
from types import SimpleNamespace

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from scripts import plot_spare_capacity as interconnector
from scripts import plot_fuel_spare_capacity as fuel


@pytest.mark.parametrize("module,campaign", [(interconnector, "interconnector"), (fuel, "fuel")])
def test_three_network_variants_and_missing_cases(tmp_path, monkeypatch, module, campaign):
    variants = ["2025", "2035_wo_V2G", "2035_w_V2G"]
    cases = ["gas_100pct", "oil_100pct", "biomass_100pct"] if campaign == "fuel" else ["se_de_dk1"]
    index = pd.date_range("2014-01-01", periods=3, freq="h")
    cfg = dict(campaign=campaign, output_root=str(tmp_path), default_variant="2025",
               variants={v: {} for v in variants}, fuels=["gas", "oil", "biomass"], plotting={})
    cells = []
    expected_loaded = []
    for variant in variants:
        paths = {case: tmp_path / f"{variant}_{case}.nc" for case in cases}
        for case, path in paths.items():
            if variant == "2035_w_V2G" and case == "biomass_100pct":
                continue
            path.touch()
            expected_loaded.append(path)
        cells.append(dict(variant=variant, year="2013-2014", hours=2160,
                          start=index[0], end=index[-1], paths=paths))
        cells.append(dict(variant=variant, year="2013-2014", hours=24,
                          paths={case: tmp_path / "must_not_read.nc" for case in cases}))
    loaded = []

    def network(path):
        loaded.append(path)
        return SimpleNamespace()

    spare = pd.DataFrame({"Gas turbines": [10., 20., 30.]}, index=index)
    line = pd.Series([50., 50., 50.], index=index, name="LV headroom")
    shed = pd.Series([0., 1., 0.], index=index)
    monkeypatch.setattr(module, "load_config", lambda paths: {"disruption": cfg})
    monkeypatch.setattr(module, "event_cells", lambda config: iter(cells))
    monkeypatch.setattr(module.pypsa, "Network", network)
    monkeypatch.setattr(module, "build_colors", lambda n: {})
    monkeypatch.setattr(module, "spare_capacity", lambda n, region: (spare, line, shed))
    if campaign == "fuel":
        monkeypatch.setattr(module, "heat_spare", lambda *a: (spare, shed))
        monkeypatch.setattr(module, "common_window", lambda *a: (index[0], index[-1]))
        monkeypatch.setattr(module, "draw_panel", lambda ax, *a: ax.plot(index, shed))
    else:
        monkeypatch.setattr(module, "zoom_window", lambda *a: (index[0], index[-1]))
        monkeypatch.setattr(module, "plot_zoom", lambda *a: plt.figure(figsize=(2, 1)))
    for variant in variants:
        module.main(variant=variant)
    assert loaded == expected_loaded
    directory = tmp_path / campaign / "plots/spare_capacity"
    for variant in variants:
        assert len(list(directory.glob(f"*_{variant}_*_zoom.png"))) == (2 if campaign == "fuel" else 1)
    assert len(list(directory.glob("*_hourly.csv"))) == len(expected_loaded) * (2 if campaign == "fuel" else 1)
    with pytest.raises(ValueError, match="Unknown variant"):
        module.main(variant="2040")
