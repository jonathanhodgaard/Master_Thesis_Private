#!/bin/bash
#SBATCH --job-name=duration_plots
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# All plots of the duration campaign from existing results (nothing is solved).
# Submit from the repository root with the project's Python environment active (sbatch
# passes the environment on), e.g. on the login node:
#     sbatch run_duration_plots.sbatch                  all steps
#     sbatch run_duration_plots.sbatch timeline         2025 / 2013-2014 fuel + interconnector timeline
#     sbatch run_duration_plots.sbatch table spread     only these steps
#     sbatch run_duration_plots.sbatch capacities       DK2 base-network capacities only
#     sbatch run_duration_plots.sbatch refspread fuelrefspread  2025 / 2013-2014 linear plots
# Steps, options and per-step logs (logs/duration_plots/): scripts/run_duration_plots.sh
exec bash scripts/run_duration_plots.sh "$@"
