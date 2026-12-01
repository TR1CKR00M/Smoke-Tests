#!/usr/bin/env bash
#SBATCH --job-name=cd-c1-eval
#SBATCH --partition=l40s
#SBATCH --account=pclancy3_gpu
#SBATCH --qos=qos_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch16/pclancy3/ycao73/charged_defect_lr_20261120_r01/logs/c1-eval-%j.out
#SBATCH --error=/scratch16/pclancy3/ycao73/charged_defect_lr_20261120_r01/logs/c1-eval-%j.err

set -euo pipefail
CAMPAIGN_ROOT=/scratch16/pclancy3/ycao73/charged_defect_lr_20261120_r01
MODEL_ID="${1:?model id required}"
MODEL_FAMILY="${2:-mace}"
if ! type module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
module load python/3.11.9 pytorch/2.4.1
source "$CAMPAIGN_ROOT/envs/mace/bin/activate"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1
cd "$CAMPAIGN_ROOT"

python src/campaign/evaluate_c1.py \
  --model "$CAMPAIGN_ROOT/runs/c1_${MODEL_ID}/${MODEL_ID}.model" \
  --valid "$CAMPAIGN_ROOT/data/valid.xyz" \
  --test "$CAMPAIGN_ROOT/data/test.xyz" \
  --output-dir "$CAMPAIGN_ROOT/runs/c1_${MODEL_ID}/heldout" \
  --model-family "$MODEL_FAMILY"
