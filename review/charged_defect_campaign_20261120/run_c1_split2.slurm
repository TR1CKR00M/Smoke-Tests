#!/usr/bin/env bash
#SBATCH --job-name=cd-c1-split2
#SBATCH --partition=l40s
#SBATCH --account=pclancy3_gpu
#SBATCH --qos=qos_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --array=0-3
#SBATCH --output=/scratch16/pclancy3/ycao73/charged_defect_lr_20261120_r01/logs/c1-split2-%A_%a.out
#SBATCH --error=/scratch16/pclancy3/ycao73/charged_defect_lr_20261120_r01/logs/c1-split2-%A_%a.err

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
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export PYTHONUNBUFFERED=1
cd "$CAMPAIGN_ROOT"

case "${SLURM_ARRAY_TASK_ID}" in
  0) MODEL_ID=mace_q_split2_seed42; MODEL=MACE; SEED=42 ;;
  1) MODEL_ID=maceles_q_split2_seed42; MODEL=MACELES; SEED=42 ;;
  2) MODEL_ID=mace_q_split2_seed43; MODEL=MACE; SEED=43 ;;
  3) MODEL_ID=maceles_q_split2_seed43; MODEL=MACELES; SEED=43 ;;
  *) echo "Unknown array task ${SLURM_ARRAY_TASK_ID}" >&2; exit 2 ;;
esac
CHARGE_ARGS=(--embedding_specs="{'total_charge': {'type': 'categorical', 'per': 'graph', 'num_classes': 5, 'emb_dim': 16, 'offset': 3}}")
RUN_DIR="$CAMPAIGN_ROOT/runs/c1_${MODEL_ID}"
mkdir -p "$RUN_DIR/checkpoints" "$RUN_DIR/logs" "$RUN_DIR/results"
python -c 'import torch; assert torch.cuda.is_available(); print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu", torch.cuda.get_device_name(0))'
mace_run_train \
  --name="$MODEL_ID" \
  --model="$MODEL" \
  --train_file="$DATA_ROOT/train.xyz" \
  --valid_file="$DATA_ROOT/valid.xyz" \
  --energy_key=REF_energy \
  --forces_key=REF_forces \
  --E0s=average \
  "${CHARGE_ARGS[@]}" \
  --num_interactions=2 \
  --num_channels=64 \
  --correlation=3 \
  --max_ell=2 \
  --max_L=2 \
  --r_max=5.5 \
  --num_radial_basis=8 \
  --energy_weight=1 \
  --forces_weight=100 \
  --stress_weight=0 \
  --batch_size=4 \
  --valid_batch_size=4 \
  --max_num_epochs=100 \
  --patience=15 \
  --eval_interval=1 \
  --ema \
  --default_dtype=float32 \
  --device=cuda \
  --seed="$SEED" \
  --save_cpu \
  --work_dir="$RUN_DIR" \
  --model_dir="$RUN_DIR" \
  --checkpoints_dir="$RUN_DIR/checkpoints" \
  --log_dir="$RUN_DIR/logs" \
  --results_dir="$RUN_DIR/results"
