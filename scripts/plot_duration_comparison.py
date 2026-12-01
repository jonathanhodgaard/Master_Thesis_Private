# SPDX-License-Identifier: MIT
"""Shedding spread by outage duration, compared between networks: 2025, 2035 without V2G,
2035 with V2G.

The duration version of plot_spread_comparison.py, same grid as plot_duration_spread.py.
Standalone (not part of the Snakemake workflow). One figure:
  rows    = peak load shedding (MW), energy not served (GWh, symlog), hours with load
            shedding (symlog)
  columns = the no-outage baseline (reference), then each case (SE, DE, DK1, pairs, all)
  x-axis  = outage duration (1 hour, 1 day, 1 week, 30 days, 90 days)
  marks   = dots coloured by network, side by side within a duration; every solved
            weather year is a dot (weather years are not told apart: the spread is what
            matters); grey min-max bar over ALL solved values of that duration (up to
            weather years x 3 networks)

Electricity only, DK2, WHOLE simulated year, absolute values: the same numbers as
plot_duration_spread.py and plot_shedding_table.py. Every variant in disruption.variants
and every weather year in disruption.weather_years is read; missing runs are left out.
Metrics share the duration spread's cache CSV, so networks already read there are not
reloaded. Run from the repository root, config files merged in order (common file first)::

    pixi run python scripts/plot_duration_comparison.py config/config.disruption_common.yaml config/config.interconnector_disruption.yaml

Output: {output_root}/{campaign}/plots/duration_comparison/
    duration_comparison_<label>.png
    duration_comparison_<label>.csv     the plotted values
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.disruption_plot_helpers import load_config  # noqa: E402
from scripts.plot_duration_spread import LINTHRESH, PANELS, collect, short_label  # noqa: E402
from scripts.disruption_plot_helpers import BASE, CONFIGS, case_label  # noqa: E402

# variant -> (legend name, colour); colours as plot_spread_comparison.py (Okabe-Ito)
NETWORKS = {
    "2025": ("2025", "#0072B2"),
    "2035_wo_V2G": ("2035 without V2G", "#009E73"),
    "2035_w_V2G": ("2035 with V2G", "#D55E00"),
}
DOT_STEP = 0.2   # x distance between the networks' dots inside a duration


def network(variant):
    return NETWORKS.get(variant, (variant, "#7f7f7f"))


def plot_comparison(t, variants, n_years, cases, durations, labels, title):
    """t: rows of all variants (one per variant, weather year, case and duration)."""
    offset = {v: (i - (len(variants) - 1) / 2) * DOT_STEP for i, v in enumerate(variants)}
    xs = {h: i for i, h in enumerate(durations)}
    widths = [0.5 if c == BASE else 1.0 for c in cases]
    fig, axes = plt.subplots(len(PANELS), len(cases), figsize=(2.15 * sum(widths) + 1.5, 8.2),
                             sharey="row", squeeze=False, constrained_layout=True,
                             gridspec_kw={"width_ratios": widths})
    t = t.assign(ens_GWh=t.ens_MWh / 1e3)
    for j, case in enumerate(cases):
        sub = t[t.case == case]
        if case == BASE:   # one network per variant and weather year: a single x position
            sub = (sub.drop_duplicates(["variant", "weather_year"])
                   .assign(duration_hours=durations[0]))
            pos = {durations[0]: 0}
        else:
            pos = xs
        for i, (col, ylabel) in enumerate(PANELS):
            ax = axes[i, j]
            for h, g in sub.groupby("duration_hours"):
                if len(g) > 1:   # min-max bar over all networks and weather years
                    ax.plot([pos[h]] * 2, [g[col].min(), g[col].max()], color="#d9d9d9",
                            lw=14, solid_capstyle="butt", zorder=1)
            for v in variants:
                g = sub[sub.variant == v]
                if g.empty:
                    continue
                ax.scatter([pos[h] + offset[v] for h in g.duration_hours], g[col], s=24,
                           color=network(v)[1], edgecolor="white", lw=0.6, zorder=3,
                           clip_on=False)
            if col in LINTHRESH:
                ax.set_yscale("symlog", linthresh=LINTHRESH[col], linscale=0.5)
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"
                                                           if v >= 1 or v == 0 else f"{v:g}"))
            ax.grid(axis="y", color="#e6e6e6", lw=0.6)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            last = i == len(PANELS) - 1
            if case == BASE:
                ax.set_xlim(-0.6, 0.6)
                ax.set_xticks([0], ["no\noutage"] if last else [""])
            else:
                ax.set_xlim(-0.5, len(durations) - 0.5)
                ax.set_xticks(range(len(durations)),
                              [short_label(h) for h in durations] if last
                              else [""] * len(durations), fontsize=8)
            if j == 0:
                ax.set_ylabel(ylabel, fontsize=9)
        name = "no outage\n(reference)" if case == BASE else case_label(case, labels)
        solved = sub.drop_duplicates(["variant", "weather_year"]).shape[0]
        axes[0, j].set_title(f"{name}\n[{solved}/{len(variants) * n_years} runs]", fontsize=9)
    for i, (col, _) in enumerate(PANELS):   # shared row limits from all panels, set once
        top = float(t[col].max()) if len(t) else 0.0
        top = (top * 2.0 if col in LINTHRESH else top * 1.08) if top > 0 else 1.0
        axes[i, 0].set_ylim(0, max(top, 1.0))
    handles = [plt.Line2D([], [], marker="o", ls="", ms=6, color=network(v)[1],
                          mec="white") for v in variants]
    names = [network(v)[0] for v in variants]
    handles.append(plt.Line2D([], [], color="#d9d9d9", lw=6))
    names.append("min-max over networks and weather years")
    fig.legend(handles, names, loc="outside lower center", ncol=len(names), frameon=False,
               fontsize=8.5, title="network (one dot per solved weather year)",
               title_fontsize=9)
    fig.suptitle(title, fontsize=10.5)
    return fig


def main(*config_paths):
    cfg = load_config(config_paths or CONFIGS)["disruption"]
    opts = cfg.get("plotting", {})
    region, label = opts.get("region", "DK0 0AC"), opts.get("region_label", "DK2")
    noise = float(opts.get("shed_noise_mw", 0.1))
    labels = opts.get("case_labels") or {}
    plots = Path(cfg["output_root"]) / cfg["campaign"] / "plots"
    cache = plots / "duration_spread" / f"duration_spread_{label}.csv"
    cache.parent.mkdir(parents=True, exist_ok=True)
    fig_dir = plots / "duration_comparison"
    fig_dir.mkdir(parents=True, exist_ok=True)

    t = collect(cfg, region, noise, cache)
    if t.empty:
        print("nothing solved yet")
        return
    # keep the shared cache complete for plot_duration_spread.py as well
    t.to_csv(cache, index=False)
    variants = [v for v in cfg["variants"] if (t.variant == v).any()]
    missing = [v for v in cfg["variants"] if v not in variants]
    if missing:
        print(f"no solved runs yet for: {', '.join(missing)}")
    t.drop(columns=["path", "network_mtime"]).to_csv(
        fig_dir / f"duration_comparison_{label}.csv", index=False)
    cases = [BASE] + list(dict.fromkeys(c for c in t.case if c != BASE))
    durations = sorted(int(h) for h in t.duration_hours.unique())
    fig = plot_comparison(t, variants, len(cfg["weather_years"]), cases, durations, labels,
                          f"Electricity load shedding in {label} over the whole year, by "
                          "outage duration: networks compared")
    png = fig_dir / f"duration_comparison_{label}.png"
    fig.savefig(png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {png}")


if __name__ == "__main__":
    main(*sys.argv[1:])
