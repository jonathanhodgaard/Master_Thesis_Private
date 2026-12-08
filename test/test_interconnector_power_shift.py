"""Electricity shifts include cut cables (as gross import/export) and natural demand
signs, without a % filter."""
import matplotlib.pyplot as plt
import pandas as pd
import pytest

from scripts import plot_compensation as plot


def energy_table():
    rows = []
    for case, values in [(plot.BASE, [20, 0, 0, 30, 90, 100, 0]),
                         ("se", [70, 20, 5, 10, 90, 0, 5])]:
        groups = [("supply", "Biomass CHP", "#999944"), ("supply", "Oil", "#333333"),
                  ("supply", plot.SHED, "#dd2e23"), ("use", "Power-to-heat", "#44dd55"),
                  ("use", "Electricity demand", "#aaaaaa"), ("link", "Øresund (SE)", "#55aa33"),
                  ("storage", "Storage", "#777777")]
        for (kind, group, color), value in zip(groups, values):
            rows.append(dict(weather_year="2013-2014", duration_hours=2160, case=case,
                             kind=kind, group=group, GWh=value, color=color))
            if kind == "link":   # gross flows of a one-directional cable
                for gross, v in (("import", max(value, 0)), ("export", max(-value, 0))):
                    rows.append(dict(weather_year="2013-2014", duration_hours=2160, case=case,
                                     kind=gross, group=group, GWh=v, color=color))
        for group, value in [("Heat demand", -100), ("Biomass CHP", 100)]:
            rows.append(dict(weather_year="2013-2014", duration_hours=2160, case=case,
                             kind="heat", group=group, GWh=value, color="#999944"))
    rows.append(dict(weather_year="2013-2014", duration_hours=2160, case="se",
                     kind="cut", group="Øresund (SE)", GWh=0, color=""))
    return pd.DataFrame(rows)


def test_shift_signs_cut_cables_and_balance():
    table = energy_table()
    shift, style = plot.power_shift(table, "2013-2014", "se", plot.BASE)
    assert shift["Import: Øresund (SE)"] == -100
    assert shift["Biomass CHP"] == 50
    assert shift["Oil"] == 20
    assert shift[plot.SHED] == 5
    assert shift["Power-to-heat"] == -20  # less use, not a +20 compensation contribution
    assert shift["Storage"] == 5
    assert style["Power-to-heat"][1]
    assert not style[plot.SHED][1]
    assert sum(value * (-1 if style[group][1] else 1) for group, value in shift.items()) == 0
    assert "Heat demand" not in shift
    assert "Balance residual" not in shift
    assert plot.power_shift(table[table.case.ne(plot.BASE)], "2013-2014", "se", plot.BASE) is None
    assert plot.power_shift(table, "2013-2014", "missing", plot.BASE) is None


def lost_export_table(gwh):
    """No-outage run exports `gwh` on the cable the case cuts."""
    table = energy_table()
    base = table.case.eq(plot.BASE)
    table.loc[base & table.kind.eq("link"), "GWh"] = -gwh
    table.loc[base & table.kind.eq("import"), "GWh"] = 0
    table.loc[base & table.kind.eq("export"), "GWh"] = gwh
    return table


def test_cut_cable_export_shows_as_export_turned_down_not_more_import():
    shift, style = plot.power_shift(lost_export_table(986), "2013-2014", "se", plot.BASE)
    assert shift["Export: Øresund (SE)"] == -986
    assert "Import: Øresund (SE)" not in shift   # no gross import in either run
    assert style["Export: Øresund (SE)"][1]       # hatched: flow out of DK2
    assert shift.attrs["net"]["Øresund (SE)"] == (-986, 0)
    assert shift.attrs["cut"] == ["Øresund (SE)"]
    fig = plot.power_plot({"se": (shift, style)}, ["se"], {}, {"se"}, "90 days")
    assert any("net -986 → +0" in t.get_text() for t in fig.axes[0].texts)
    plt.close(fig)


def test_tables_without_gross_flows_fall_back_to_net_import():
    table = energy_table()
    table = table[~table.kind.isin(["import", "export"])]
    shift, _ = plot.power_shift(table, "2013-2014", "se", plot.BASE)
    assert shift["Net import: Øresund (SE)"] == -100
    assert not any(g.startswith(("Import: ", "Export: ")) for g in shift.index)


def test_small_or_lost_export_cases_are_still_shown():
    shift = plot.power_shift(lost_export_table(1), "2013-2014", "se", plot.BASE)
    assert shift[0]["Export: Øresund (SE)"] == -1
    fig = plot.power_plot({"se": shift}, ["se", "de"], {}, {"se"}, "90 days")
    assert len(fig.axes[0].patches) > 0  # no lost-import minimum filters the shift column
    assert any(text.get_text() == "not solved" for text in fig.axes[0].texts)
    plt.close(fig)


@pytest.mark.parametrize("variant", ["2025", "2035_wo_V2G", "2035_w_V2G"])
def test_compensation_keeps_old_figures_and_adds_power_outputs(tmp_path, monkeypatch, variant):
    cfg = {"campaign": "interconnector", "default_variant": "2025", "variants": {variant: {}},
           "default_weather_year": "2013-2014", "weather_years": {"2013-2014": {}},
           "output_root": str(tmp_path), "plotting": {}}
    monkeypatch.setattr(plot, "load_config", lambda paths: {"disruption": cfg})
    monkeypatch.setattr(plot, "collect", lambda *a: energy_table())
    monkeypatch.setattr(plot, "event_cells", lambda config: iter([
        dict(variant=variant, year="2013-2014", hours=2160,
             start=pd.Timestamp("2013-12-01"), end=pd.Timestamp("2014-03-01"))]))
    plot.main(variant=variant)
    directory = tmp_path / "interconnector/plots/compensation"
    stem = f"DK2_{variant}_2013-2014_2160h"
    assert (directory / f"compensation_{stem}.png").exists()
    assert (directory / f"heat_shift_{stem}.png").exists()
    assert (directory / f"power_shift_{stem}.png").exists()
    assert (directory / f"power_shift_{stem}.svg").exists()
    values = pd.read_csv(directory / f"power_shift_DK2_{variant}.csv").set_index("technology")
    assert values.at["Import: Øresund (SE)", "GWh"] == -100
    assert values.at["Power-to-heat", "GWh"] == -20
    assert values.at["Power-to-heat", "is_use"]
    assert values.at["Import: Øresund (SE)", "cut"]
    net = values.loc["Net import: Øresund (SE)"]
    assert net.GWh == -100 and not net.in_figure
    assert (net.net_import_no_outage_GWh, net.net_import_case_GWh) == (100, 0)
    assert set(values.variant.astype(str)) == {variant}
