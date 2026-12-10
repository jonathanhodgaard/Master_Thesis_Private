"""Fuel power shift: cables as gross import and export, so less export is not more import."""
import matplotlib.pyplot as plt
import pandas as pd

from scripts import plot_fuel_compensation as plot


def energy(case_rows):
    """case -> {column: (group, pos_GWh, neg_GWh)}; net = pos - neg."""
    return pd.DataFrame([dict(case=case, column=col, group=g, net_GWh=p - n, pos_GWh=p,
                              neg_GWh=n, color="#55aa33")
                         for case, cols in case_rows.items()
                         for col, (g, p, n) in cols.items()])


def test_less_export_shows_as_export_turned_down():
    e = energy({plot.BASE: {"Link::kontek": ("Kontek (DE)", 10, 500),
                            "Link::chp": ("Gas CHP", 300, 0),
                            "Link::hp": ("Heat pumps", 0, 100)},
                "gas_100pct": {"Link::kontek": ("Kontek (DE)", 30, 120),
                               "Link::chp": ("Gas CHP", 0, 0),
                               "Link::hp": ("Heat pumps", 0, 200)}})
    shift, style = plot.shift(e, "gas_100pct")
    assert shift["Export: Kontek (DE)"] == -380   # export turned down
    assert shift["Import: Kontek (DE)"] == 20     # gross import turned up
    assert "Import: Kontek (DE)" in style and not style["Import: Kontek (DE)"][1]
    assert style["Export: Kontek (DE)"][1]        # hatched, like own use
    assert shift["Heat pumps"] == 100
    assert shift["Gas CHP"] == -300
    # balance: what goes up equals what goes down once uses and exports are flipped
    assert sum(v * (-1 if style[g][1] else 1) for g, v in shift.items()) == 0
    order = plot.shift_order(shift.index, {g for g, st in style.items() if st[1]})
    assert order.index("Export: Kontek (DE)") > order.index("Heat pumps")
    fig = plot.shift_plot({"gas_100pct": (shift, style)}, ["gas_100pct"], {}, {"gas_100pct"},
                          "90 days", "electricity output and use")
    assert {t.get_text() for t in fig.axes[0].get_legend().get_texts()} >= {
        "Export: Kontek (DE)", "Import: Kontek (DE)"}
    plt.close(fig)


def test_unchanged_gross_flow_is_left_out():
    e = energy({plot.BASE: {"Link::kontek": ("Kontek (DE)", 0, 500)},
                "gas_100pct": {"Link::kontek": ("Kontek (DE)", 0, 400)}})
    shift, _ = plot.shift(e, "gas_100pct")
    assert list(shift.index) == ["Export: Kontek (DE)"]


def test_heat_pumps_and_resistive_heaters_are_uses_of_power_but_sources_of_heat():
    def rows(sign):
        flow = lambda v: (0, v) if sign < 0 else (v, 0)
        return energy({plot.BASE: {"Link::hp": ("Heat pumps", *flow(100)),
                                   "Link::rh": ("Resistive heaters", *flow(50))},
                       "gas_100pct": {"Link::hp": ("Heat pumps", *flow(120)),
                                      "Link::rh": ("Resistive heaters", *flow(80))}})
    for sign, hatched in ((-1, True), (1, False)):
        shift, style = plot.shift(rows(sign), "gas_100pct")
        assert shift["Heat pumps"] == 20 and shift["Resistive heaters"] == 30  # turned up
        assert style["Heat pumps"][1] is hatched
        assert style["Resistive heaters"][1] is hatched
