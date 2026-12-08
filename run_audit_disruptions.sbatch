#!/bin/bash
#SBATCH --job-name=audit_disruptions
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --chdir=/work/users/s203684/projects/Master_Thesis_Private
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
source /home/s203684/miniforge3/etc/profile.d/conda.sh
conda activate "$PWD/.conda-env"
export PYTHONDONTWRITEBYTECODE=1
# Does not import Gurobi, solve networks, or submit the suggested retry commands.
python -u scripts/audit_disruption_campaign.py --sacct "$@"
