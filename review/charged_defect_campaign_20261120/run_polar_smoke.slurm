#!/usr/bin/env bash
#SBATCH --job-name=cd-polar-smoke
#SBATCH --partition=l40s
#SBATCH --account=pclancy3_gpu
#SBATCH --qos=qos_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch16/pclancy3/ycao73/charged_defect_lr_20261120_r01/logs/polar-smoke-%j.out
#SBATCH --error=/scratch16/pclancy3/ycao73/charged_defect_lr_20261120_r01/logs/polar-smoke-%j.err

set -euo pipefail
CAMPAIGN_ROOT=/scratch16/pclancy3/ycao73/charged_defect_lr_20261120_r01
if ! type module >/dev/null 2>&1; then
  source /etc/profile.d/modules.sh
fi
module load python/3.11.9 pytorch/2.4.1
source "$CAMPAIGN_ROOT/envs/mace/bin/activate"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1
cd "$CAMPAIGN_ROOT"

python "$CAMPAIGN_ROOT/src/campaign/run_polar_smoke.py" \
  --model "$CAMPAIGN_ROOT/models/reference/MACE-POLAR-1-M.model" \
  --structure "$CAMPAIGN_ROOT/data/smoke_valid.xyz" \
  --output "$CAMPAIGN_ROOT/runs/polar_1m_zero_shot_smoke/audit_charge_matched_frames.json"
