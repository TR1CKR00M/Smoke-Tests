#!/usr/bin/env bash
#SBATCH --job-name=dpa-born-diag
#SBATCH --partition=l40s
#SBATCH --account=pclancy3_gpu
#SBATCH --qos=qos_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-1%1
#SBATCH --output=/scratch16/pclancy3/ycao73/erstream_chargebench_20261130_r01/logs/dpa-born-%A_%a.out
#SBATCH --error=/scratch16/pclancy3/ycao73/erstream_chargebench_20261130_r01/logs/dpa-born-%A_%a.err

set -euo pipefail
ROOT=/scratch16/pclancy3/ycao73/erstream_chargebench_20261130_r01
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
source "$ROOT/envs/dpa4c-er/bin/activate"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export WARP_CACHE_PATH="$ROOT/warp_cache/${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$WARP_CACHE_PATH"
cd "$ROOT"

case "${SLURM_ARRAY_TASK_ID}" in
  0) SEED=42 ;;
  1) SEED=43 ;;
  *) echo "Unknown task id ${SLURM_ARRAY_TASK_ID}" >&2; exit 2 ;;
esac
NAME=DPA4C-ER-scratch-seed${SEED}
MODEL="$ROOT/runs/dpa4c_er_seed${SEED}/model_ema.ckpt.pt"
[[ -s "$MODEL" ]] || { echo "Missing checkpoint: $MODEL" >&2; exit 2; }
python "$ROOT/project/response_diagnostics.py" \
  --model "$MODEL" --model-name "$NAME" --model-family dpa4c_er --dtype float32 \
  --test "$ROOT/data/test.xyz" --output-dir "$ROOT/results/response_diagnostics/$NAME"
