#!/bin/bash
#SBATCH --job-name=greta_ti_figure
#SBATCH --output=logs/ti_figure_%j.out
#SBATCH --error=logs/ti_figure_%j.err
#SBATCH --mem=8G
#SBATCH --cpus-per-task=1
#SBATCH --time=00:30:00
#SBATCH --partition=serics_gpu
# CellRank vs Palantir comparison figure for share_seq (plot_code/ti_comparison_figure.py).
set -euo pipefail
PROJECT=${PROJECT:-/home/lmartini/alessia/greta}
cd "$PROJECT"
apptainer exec --bind "$(dirname "$PROJECT"):$(dirname "$PROJECT")" container/nc.sif \
    python plot_code/ti_comparison_figure.py --root output/share_seq --out output/share_seq/lineage_figures
