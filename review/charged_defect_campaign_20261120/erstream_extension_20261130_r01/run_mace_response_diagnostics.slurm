#!/usr/bin/env bash
#SBATCH --job-name=er-born-mace
#SBATCH --partition=l40s
#SBATCH --account=pclancy3_gpu
#SBATCH --qos=qos_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-5%1
#SBATCH --output=/scratch16/pclancy3/ycao73/erstream_chargebench_20261130_r01/logs/mace-born-%A_%a.out
#SBATCH --error=/scratch16/pclancy3/ycao73/erstream_chargebench_20261130_r01/logs/mace-born-%A_%a.err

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
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export WARP_CACHE_PATH="$ROOT/warp_cache/${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$WARP_CACHE_PATH"
cd "$ROOT"

case "${SLURM_ARRAY_TASK_ID}" in
  0) NAME=MACE-ER-T1-scratch-seed42 MODEL="$ROOT/runs/mace_er_t1_seed42/mace_er_t1_seed42.model" DTYPE=float32 ;;
  1) NAME=MACE-ER-T1-scratch-seed43 MODEL="$ROOT/runs/mace_er_t1_seed43/mace_er_t1_seed43.model" DTYPE=float32 ;;
  2) NAME=MACE-ER-T2-scratch-seed42 MODEL="$ROOT/runs/mace_er_t2_seed42/mace_er_t2_seed42.model" DTYPE=float32 ;;
  3) NAME=MACE-ER-T2-scratch-seed43 MODEL="$ROOT/runs/mace_er_t2_seed43/mace_er_t2_seed43.model" DTYPE=float32 ;;
  4) NAME=MACE-ER-OMAT-medium-FT-seed42 MODEL="$ROOT/runs/mace_er_omat_ft_seed42/mace_er_omat_ft_seed42.model" DTYPE=float64 ;;
  5) NAME=MACE-ER-OMAT-medium-FT-seed43 MODEL="$ROOT/runs/mace_er_omat_ft_seed43/mace_er_omat_ft_seed43.model" DTYPE=float64 ;;
  *) echo "Unknown task id ${SLURM_ARRAY_TASK_ID}" >&2; exit 2 ;;
esac
[[ -s "$MODEL" ]] || { echo "Missing checkpoint: $MODEL" >&2; exit 2; }
python "$ROOT/project/response_diagnostics.py" \
  --model "$MODEL" --model-name "$NAME" --model-family mace_er --dtype "$DTYPE" \
  --test "$ROOT/data/test.xyz" --output-dir "$ROOT/results/response_diagnostics/$NAME"
