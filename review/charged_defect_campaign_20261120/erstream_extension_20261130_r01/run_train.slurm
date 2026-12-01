#!/usr/bin/env bash
#SBATCH --job-name=er-c1-fit
#SBATCH --partition=l40s
#SBATCH --account=pclancy3_gpu
#SBATCH --qos=qos_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --array=0-5%1
#SBATCH --output=/scratch16/pclancy3/ycao73/erstream_chargebench_20261130_r01/logs/train-%A_%a.out
#SBATCH --error=/scratch16/pclancy3/ycao73/erstream_chargebench_20261130_r01/logs/train-%A_%a.err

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
source "$ROOT/envs/mace-er/bin/activate"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export PYTHONUNBUFFERED=1
export WARP_CACHE_PATH="$ROOT/warp_cache/${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$WARP_CACHE_PATH"
cd "$ROOT"

case "${SLURM_ARRAY_TASK_ID}" in
  0) ARM=mace_er_t1 SEED=42 ;;
  1) ARM=mace_er_t1 SEED=43 ;;
  2) ARM=mace_er_t2 SEED=42 ;;
  3) ARM=mace_er_t2 SEED=43 ;;
  4) ARM=mace_er_omat_ft SEED=42 ;;
  5) ARM=mace_er_omat_ft SEED=43 ;;
  *) echo "Unknown task id ${SLURM_ARRAY_TASK_ID}" >&2; exit 2 ;;
esac

RUN_ID="${ARM}_seed${SEED}"
RUN_DIR="$ROOT/runs/$RUN_ID"
mkdir -p "$RUN_DIR/checkpoints" "$RUN_DIR/logs" "$RUN_DIR/results"
python -c 'import torch; assert torch.cuda.is_available(); print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu", torch.cuda.get_device_name(0))'
mace_er_run_train \
  --config "$ROOT/configs/${ARM}.yaml" \
  --name="$RUN_ID" \
  --train_file="$ROOT/data/train.xyz" \
  --valid_file="$ROOT/data/valid.xyz" \
  --seed="$SEED" \
  --device=cuda \
  --work_dir="$RUN_DIR" \
  --model_dir="$RUN_DIR" \
  --checkpoints_dir="$RUN_DIR/checkpoints" \
  --log_dir="$RUN_DIR/logs" \
  --results_dir="$RUN_DIR/results"

sha256sum "$RUN_DIR/$RUN_ID.model" > "$RUN_DIR/checkpoint.sha256"
date -u +%FT%TZ > "$RUN_DIR/completed_utc.txt"
