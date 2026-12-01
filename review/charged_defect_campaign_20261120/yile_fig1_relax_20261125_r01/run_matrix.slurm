#!/usr/bin/env bash
#SBATCH --job-name=yile-f1-relax
#SBATCH --partition=l40s
#SBATCH --account=pclancy3_gpu
#SBATCH --qos=qos_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --array=0-28%4
#SBATCH --output=/scratch16/pclancy3/ycao73/charged_defect_lr_20261120_r01/runs/yile_fig1_relax_20261125_r01/logs/relax-%A_%a.out
#SBATCH --error=/scratch16/pclancy3/ycao73/charged_defect_lr_20261120_r01/runs/yile_fig1_relax_20261125_r01/logs/relax-%A_%a.err

set -euo pipefail
ROOT=/scratch16/pclancy3/ycao73/charged_defect_lr_20261120_r01
RUN="$ROOT/runs/yile_fig1_relax_20261125_r01"
DATA="$ROOT/data/raw/1_FM_benchmark/V_Sb1/DFT_PBE"
if ! type module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
module load python/3.11.9 pytorch/2.4.1
source "$ROOT/envs/mace/bin/activate"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
cd "$RUN/project"

TASK=${SLURM_ARRAY_TASK_ID}
ROW=$(sed -n "$((TASK+2))p" "$RUN/model_matrix.tsv")
IFS=$'\t' read -r MODEL_NAME KIND CHARGES SEED SCOPE OVERLAP MODEL_PATH MODEL_SHA <<< "$ROW"
if [[ -z "${MODEL_NAME:-}" || ! -f "$MODEL_PATH" ]]; then
  echo "Invalid model row task=$TASK: $ROW" >&2
  exit 2
fi
MODEL_SPEC="$MODEL_PATH"
if [[ "$KIND" == "polar" ]]; then MODEL_SPEC="polar:$MODEL_PATH"; fi
IFS=',' read -r -a CHARGE_ARGS <<< "$CHARGES"
python script/mace_relax_comparison.py \
  --data-root "$DATA" \
  --model "$MODEL_NAME=$MODEL_SPEC" \
  --device cuda \
  --dtype float32 \
  --head omat_pbe \
  --charges "${CHARGE_ARGS[@]}" \
  --distortions D_-60 D_-50 D_-40 D_-30 D_-20 D_-10 D_0 D_10 D_20 D_30 D_40 D_50 D_60 \
  --fmax 0.05 \
  --steps 200 \
  --local-cutoff 4.0 \
  --output-dir "$RUN/results/$MODEL_NAME"
