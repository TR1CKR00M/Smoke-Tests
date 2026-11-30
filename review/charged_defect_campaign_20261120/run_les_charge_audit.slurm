#!/usr/bin/env bash
#SBATCH --job-name=cd-les-audit
#SBATCH --partition=l40s
#SBATCH --account=pclancy3_gpu
#SBATCH --qos=qos_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=/scratch16/pclancy3/ycao73/charged_defect_lr_20261120_r01/logs/les-audit-%j.out
#SBATCH --error=/scratch16/pclancy3/ycao73/charged_defect_lr_20261120_r01/logs/les-audit-%j.err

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

RUN_DIR="$CAMPAIGN_ROOT/runs/les_q_conditioning_smoke"
MODEL="$RUN_DIR/les_q_conditioning_smoke.model"

python "$CAMPAIGN_ROOT/src/campaign/verify_les_smoke.py" \
  --model "$MODEL" \
  --structure "$CAMPAIGN_ROOT/data/smoke_valid.xyz" \
  --output "$RUN_DIR/compatibility_audit_direct.json"
