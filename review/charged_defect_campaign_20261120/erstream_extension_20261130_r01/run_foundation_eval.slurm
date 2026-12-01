#!/usr/bin/env bash
#SBATCH --job-name=er-c1-foundation
#SBATCH --partition=l40s
#SBATCH --account=pclancy3_gpu
#SBATCH --qos=qos_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --array=0-2%1
#SBATCH --output=/scratch16/pclancy3/ycao73/erstream_chargebench_20261130_r01/logs/foundation-eval-%A_%a.out
#SBATCH --error=/scratch16/pclancy3/ycao73/erstream_chargebench_20261130_r01/logs/foundation-eval-%A_%a.err

set -euo pipefail
ROOT=/scratch16/pclancy3/ycao73/erstream_chargebench_20261130_r01
OLD=/scratch16/pclancy3/ycao73/charged_defect_lr_20261120_r01
if ! type module >/dev/null 2>&1; then
  set +u
  source /etc/profile.d/modules.sh
  set -u
fi
module load python/3.11.9 cuda/12.6.1
LD_LIBRARY_PATH_CLEAN=""
IFS=: read -r -a LD_LIBRARY_PATH_ITEMS <<< "${LD_LIBRARY_PATH:-}"
for LD_LIBRARY_PATH_ITEM in "${LD_LIBRARY_PATH_ITEMS[@]}"; do
  [[ "$LD_LIBRARY_PATH_ITEM" == */stubs ]] && continue
  if [[ -n "$LD_LIBRARY_PATH_CLEAN" ]]; then LD_LIBRARY_PATH_CLEAN+=:; fi
  LD_LIBRARY_PATH_CLEAN+="$LD_LIBRARY_PATH_ITEM"
done
export LD_LIBRARY_PATH="$LD_LIBRARY_PATH_CLEAN"
source "$ROOT/envs/mace-er/bin/activate"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
cd "$ROOT"

case "${SLURM_ARRAY_TASK_ID}" in
  0) NAME=MACE-MH-1-zero-shot FAMILY=mace MODEL="$OLD/models/reference/mace-mh-1.model" HEAD=omat_pbe ;;
  1) NAME=MACE-MPA-0-Medium-zero-shot FAMILY=mace MODEL="$OLD/src/mace/mace/calculators/foundations_models/mace-mpa-0-medium.model" HEAD=omat_pbe ;;
  2) NAME=MACE-OMAT-0-Medium-zero-shot FAMILY=mace MODEL="$OLD/runs/yile_fig1_relax_20261125_r01/models/mace-omat-0-medium.model" HEAD=omat_pbe ;;
  *) echo "Unknown task id ${SLURM_ARRAY_TASK_ID}" >&2; exit 2 ;;
esac
[[ -s "$MODEL" ]] || { echo "Missing foundation checkpoint: $MODEL" >&2; exit 2; }
OUT="$ROOT/results/foundation_c1_seed0/$NAME/heldout"
ARGS=(--model "$MODEL" --model-family "$FAMILY" --training-seed 0 --dtype float32
      --valid "$ROOT/data/valid.xyz" --test "$ROOT/data/test.xyz" --output-dir "$OUT")
if [[ "$FAMILY" == mace ]]; then ARGS+=(--head "$HEAD"); fi
python "$ROOT/project/evaluate_mace_er_c1.py" "${ARGS[@]}"
sha256sum "$MODEL" > "$ROOT/results/foundation_c1_seed0/$NAME/model.sha256"
date -u +%FT%TZ > "$ROOT/results/foundation_c1_seed0/$NAME/evaluation_completed_utc.txt"
