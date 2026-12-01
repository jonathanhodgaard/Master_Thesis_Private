# Archived disruption plot scripts

Kept for reference only; they are not run on Sophia and are not maintained. Most were
written for the old fixed-period campaign (outages in a fixed 1 Dec - 1 Mar window, case
start/end dates in the config) and do not work with the duration campaign
(`event_windows.csv`). They import each other as `scripts.plot_*`, so they no longer run
from this folder without moving them back.

The current plots and how to run them are in `run_duration_plots.sh` (repository root:
`run_duration_plots.sbatch`). Shared helpers moved to `scripts/disruption_plot_helpers.py`;
the compensation, heat-shift and shedding-events plots of `plot_disruption_spread.py` live
on in `scripts/plot_compensation.py` and `scripts/plot_shedding_events.py`.
`plot_price_setter.py` was moved back to `scripts/` (step `setter`), split into AC and
low-voltage figures.
