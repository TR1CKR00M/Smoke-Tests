#!/usr/bin/env bash
#SBATCH --job-name=er-c1-polar-zero
#SBATCH --partition=l40s
#SBATCH --account=pclancy3_gpu
#SBATCH --qos=qos_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch16/pclancy3/ycao73/erstream_chargebench_20261130_r01/logs/polar-foundation-eval-%j.out
#SBATCH --error=/scratch16/pclancy3/ycao73/erstream_chargebench_20261130_r01/logs/polar-foundation-eval-%j.err

set -euo pipefail
ROOT=/scratch16/pclancy3/ycao73/erstream_chargebench_20261130_r01
OLD=/scratch16/pclancy3/ycao73/charged_defect_lr_20261120_r01
if ! type module >/dev/null 2>&1; then
  set +u
  source /etc/profile.d/modules.sh
  set -u
fi
module load python/3.11.9 pytorch/2.4.1
source "$OLD/envs/mace/bin/activate"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
MODEL="$OLD/models/reference/MACE-POLAR-1-M.model"
OUT="$ROOT/results/foundation_c1_seed0/MACE-POLAR-1-M-zero-shot/heldout"
[[ -s "$MODEL" ]] || { echo "Missing POLAR foundation checkpoint: $MODEL" >&2; exit 2; }
python "$ROOT/project/evaluate_mace_er_c1.py" \
  --model "$MODEL" --model-family polar --training-seed 0 --dtype float32 \
  --valid "$ROOT/data/valid.xyz" --test "$ROOT/data/test.xyz" --output-dir "$OUT"
sha256sum "$MODEL" > "$ROOT/results/foundation_c1_seed0/MACE-POLAR-1-M-zero-shot/model.sha256"
date -u +%FT%TZ > "$ROOT/results/foundation_c1_seed0/MACE-POLAR-1-M-zero-shot/evaluation_completed_utc.txt"
