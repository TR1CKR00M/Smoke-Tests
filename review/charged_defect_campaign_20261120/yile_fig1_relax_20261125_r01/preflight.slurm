#!/usr/bin/env bash
#SBATCH --job-name=yile-f1-smoke
#SBATCH --partition=l40s
#SBATCH --account=pclancy3_gpu
#SBATCH --qos=qos_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch16/pclancy3/ycao73/charged_defect_lr_20261120_r01/runs/yile_fig1_relax_20261125_r01/logs/preflight-%j.out
#SBATCH --error=/scratch16/pclancy3/ycao73/charged_defect_lr_20261120_r01/runs/yile_fig1_relax_20261125_r01/logs/preflight-%j.err

set -euo pipefail
ROOT=/scratch16/pclancy3/ycao73/charged_defect_lr_20261120_r01
RUN="$ROOT/runs/yile_fig1_relax_20261125_r01"
if ! type module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
module load python/3.11.9 pytorch/2.4.1
source "$ROOT/envs/mace/bin/activate"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
cd "$RUN"
python preflight_models.py
