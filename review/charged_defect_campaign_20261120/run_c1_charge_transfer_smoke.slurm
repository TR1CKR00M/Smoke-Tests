#!/usr/bin/env bash
#SBATCH --job-name=cd-ct-smoke
#SBATCH --partition=l40s
#SBATCH --account=pclancy3_gpu
#SBATCH --qos=qos_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch16/pclancy3/ycao73/charged_defect_lr_20261120_r01/logs/c1-ct-smoke-%j.out
#SBATCH --error=/scratch16/pclancy3/ycao73/charged_defect_lr_20261120_r01/logs/c1-ct-smoke-%j.err

set -euo pipefail
set +u
CAMPAIGN_ROOT=/scratch16/pclancy3/ycao73/charged_defect_lr_20261120_r01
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

DATA_ROOT="$CAMPAIGN_ROOT/data/charge_transfer_loo/q_m2"
RUN_DIR="$CAMPAIGN_ROOT/runs/c1_ct_continuous_embedding_smoke"
mkdir -p "$RUN_DIR/checkpoints" "$RUN_DIR/logs" "$RUN_DIR/results"
CHARGE_ARGS=(--embedding_specs="{'total_charge': {'type': 'continuous', 'per': 'graph', 'in_dim': 1, 'emb_dim': 16}, 'total_spin': {'type': 'categorical', 'per': 'graph', 'num_classes': 2, 'emb_dim': 8, 'offset': -1}}")
python -c 'import torch; assert torch.cuda.is_available(); print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu", torch.cuda.get_device_name(0))'

mace_run_train \
  --name=ct_continuous_embedding_smoke \
  --model=MACE \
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
  --max_num_epochs=1 \
  --patience=1 \
  --eval_interval=1 \
  --ema \
  --default_dtype=float32 \
  --device=cuda \
  --seed=4202 \
  --save_cpu \
  --work_dir="$RUN_DIR" \
  --model_dir="$RUN_DIR" \
  --checkpoints_dir="$RUN_DIR/checkpoints" \
  --log_dir="$RUN_DIR/logs" \
  --results_dir="$RUN_DIR/results"

MODEL="$RUN_DIR/ct_continuous_embedding_smoke.model"
if [[ ! -f "$MODEL" ]]; then
  MODEL=$(find "$RUN_DIR" -maxdepth 2 -type f -name '*.model' | head -1)
fi
python "$CAMPAIGN_ROOT/evaluate_c1_charge_transfer.py" \
  --model "$MODEL" \
  --test "$DATA_ROOT/test.xyz" \
  --charge -2 \
  --training-seed 4202 \
  --output-dir "$RUN_DIR/heldout_smoke"
