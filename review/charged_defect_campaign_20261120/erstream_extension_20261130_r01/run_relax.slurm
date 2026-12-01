#!/usr/bin/env bash
#SBATCH --job-name=er-fig1-relax
#SBATCH --partition=l40s
#SBATCH --account=pclancy3_gpu
#SBATCH --qos=qos_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --array=0-5%1
#SBATCH --output=/scratch16/pclancy3/ycao73/erstream_chargebench_20261130_r01/logs/relax-%A_%a.out
#SBATCH --error=/scratch16/pclancy3/ycao73/erstream_chargebench_20261130_r01/logs/relax-%A_%a.err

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
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export WARP_CACHE_PATH="$ROOT/warp_cache/${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$WARP_CACHE_PATH"
cd "$ROOT"

case "${SLURM_ARRAY_TASK_ID}" in
  0) ARM=mace_er_t1 SEED=42 MODEL_NAME=MACE-ER-T1-scratch-seed42 DTYPE=float32 ;;
  1) ARM=mace_er_t1 SEED=43 MODEL_NAME=MACE-ER-T1-scratch-seed43 DTYPE=float32 ;;
  2) ARM=mace_er_t2 SEED=42 MODEL_NAME=MACE-ER-T2-scratch-seed42 DTYPE=float32 ;;
  3) ARM=mace_er_t2 SEED=43 MODEL_NAME=MACE-ER-T2-scratch-seed43 DTYPE=float32 ;;
  4) ARM=mace_er_omat_ft SEED=42 MODEL_NAME=MACE-ER-OMAT-medium-FT-seed42 DTYPE=float64 ;;
  5) ARM=mace_er_omat_ft SEED=43 MODEL_NAME=MACE-ER-OMAT-medium-FT-seed43 DTYPE=float64 ;;
  *) echo "Unknown task id ${SLURM_ARRAY_TASK_ID}" >&2; exit 2 ;;
esac
RUN_ID="${ARM}_seed${SEED}"
MODEL_PATH="$ROOT/runs/$RUN_ID/$RUN_ID.model"
if [[ ! -s "$MODEL_PATH" ]]; then
  echo "Missing trained checkpoint: $MODEL_PATH" >&2
  exit 2
fi
python "$ROOT/project/mace_er_relax_comparison.py" \
  --data-root "$OLD/data/raw/1_FM_benchmark/V_Sb1/DFT_PBE" \
  --model "$MODEL_NAME=er:$MODEL_PATH" \
  --device cuda \
  --dtype "$DTYPE" \
  --charges mi3 mi2 mi1 neu pl1 \
  --distortions D_-60 D_-50 D_-40 D_-30 D_-20 D_-10 D_0 D_10 D_20 D_30 D_40 D_50 D_60 Unperturbed Rattled \
  --fmax 0.05 \
  --steps 200 \
  --local-cutoff 4.0 \
  --output-dir "$ROOT/results/$MODEL_NAME"

sha256sum "$MODEL_PATH" > "$ROOT/results/$MODEL_NAME/model.sha256"
(cd "$ROOT" && find "results/$MODEL_NAME/raw" -type f -name '*.extxyz' -print0 | sort -z | xargs -0 -r sha256sum) \
  > "$ROOT/results/$MODEL_NAME/raw_outputs.sha256"
date -u +%FT%TZ > "$ROOT/results/$MODEL_NAME/relax_completed_utc.txt"
