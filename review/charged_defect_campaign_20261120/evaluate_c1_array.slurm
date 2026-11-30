#!/usr/bin/env bash
#SBATCH --job-name=cd-c1-eval
#SBATCH --partition=l40s
#SBATCH --account=pclancy3_gpu
#SBATCH --qos=qos_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --array=0-2
#SBATCH --output=/scratch16/pclancy3/ycao73/charged_defect_lr_20261120_r01/logs/c1-eval-%A_%a.out
#SBATCH --error=/scratch16/pclancy3/ycao73/charged_defect_lr_20261120_r01/logs/c1-eval-%A_%a.err

set -euo pipefail
CAMPAIGN_ROOT=/scratch16/pclancy3/ycao73/charged_defect_lr_20261120_r01
if ! type module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
module load python/3.11.9 pytorch/2.4.1
source "$CAMPAIGN_ROOT/envs/mace/bin/activate"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1

case "${SLURM_ARRAY_TASK_ID}" in
  0) MODEL_ID=mace_q_seed42; MODEL_FAMILY=mace ;;
  1) MODEL_ID=maceles_q_seed42; MODEL_FAMILY=mace ;;
  2) MODEL_ID=polarmace_ft_seed42; MODEL_FAMILY=polar ;;
  *) echo "Unknown array task ${SLURM_ARRAY_TASK_ID}" >&2; exit 2 ;;
esac

cd "$CAMPAIGN_ROOT"
python src/campaign/evaluate_c1.py \
  --model "$CAMPAIGN_ROOT/runs/c1_${MODEL_ID}/${MODEL_ID}.model" \
  --valid "$CAMPAIGN_ROOT/data/valid.xyz" \
  --test "$CAMPAIGN_ROOT/data/test.xyz" \
  --output-dir "$CAMPAIGN_ROOT/runs/c1_${MODEL_ID}/heldout" \
  --model-family "$MODEL_FAMILY"
