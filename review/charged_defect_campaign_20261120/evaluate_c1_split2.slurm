#!/usr/bin/env bash
#SBATCH --job-name=cd-c1-split2ev
#SBATCH --partition=l40s
#SBATCH --account=pclancy3_gpu
#SBATCH --qos=qos_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --array=0-3
#SBATCH --output=/scratch16/pclancy3/ycao73/charged_defect_lr_20261120_r01/logs/c1-split2eval-%A_%a.out
#SBATCH --error=/scratch16/pclancy3/ycao73/charged_defect_lr_20261120_r01/logs/c1-split2eval-%A_%a.err

set -euo pipefail
set +u
CAMPAIGN_ROOT=/scratch16/pclancy3/ycao73/charged_defect_lr_20261120_r01
DATA_ROOT="$CAMPAIGN_ROOT/data/split_seed_20261122"
if ! type module >/dev/null 2>&1; then
  export ENABLE_LMOD="${ENABLE_LMOD:-}"
  source /etc/profile.d/modules.sh
fi
module load python/3.11.9 pytorch/2.4.1
set -u
source "$CAMPAIGN_ROOT/envs/mace/bin/activate"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1

case "${SLURM_ARRAY_TASK_ID}" in
  0) MODEL_ID=mace_q_split2_seed42; SEED=42 ;;
  1) MODEL_ID=maceles_q_split2_seed42; SEED=42 ;;
  2) MODEL_ID=mace_q_split2_seed43; SEED=43 ;;
  3) MODEL_ID=maceles_q_split2_seed43; SEED=43 ;;
  *) echo "Unknown array task ${SLURM_ARRAY_TASK_ID}" >&2; exit 2 ;;
esac

cd "$CAMPAIGN_ROOT"
python src/campaign/evaluate_c1.py \
  --model "$CAMPAIGN_ROOT/runs/c1_${MODEL_ID}/${MODEL_ID}.model" \
  --valid "$DATA_ROOT/valid.xyz" \
  --test "$DATA_ROOT/test.xyz" \
  --output-dir "$CAMPAIGN_ROOT/runs/c1_${MODEL_ID}/heldout" \
  --model-family mace \
  --training-seed "$SEED"
