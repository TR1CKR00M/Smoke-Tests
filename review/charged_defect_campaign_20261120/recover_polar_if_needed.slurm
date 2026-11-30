#!/usr/bin/env bash
#SBATCH --job-name=cd-c1-polrec
#SBATCH --partition=l40s
#SBATCH --account=pclancy3_gpu
#SBATCH --qos=qos_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --dependency=afterany:33260051_2
#SBATCH --output=/scratch16/pclancy3/ycao73/charged_defect_lr_20261120_r01/logs/c1-polrec-%j.out
#SBATCH --error=/scratch16/pclancy3/ycao73/charged_defect_lr_20261120_r01/logs/c1-polrec-%j.err

set -euo pipefail
CAMPAIGN_ROOT=/scratch16/pclancy3/ycao73/charged_defect_lr_20261120_r01
MODEL_ID=polarmace_ft_seed42
RUN_DIR="$CAMPAIGN_ROOT/runs/c1_${MODEL_ID}"
FINAL_MODEL="$RUN_DIR/${MODEL_ID}.model"

if ! type module >/dev/null 2>&1; then
  source /etc/profile.d/modules.sh
fi
module load python/3.11.9 pytorch/2.4.1
source "$CAMPAIGN_ROOT/envs/mace/bin/activate"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export PYTHONUNBUFFERED=1
cd "$CAMPAIGN_ROOT"

# The original four-hour run may finish normally or stop on its time limit.
# Skip in the former case; otherwise resume optimizer/model state from the
# latest MACE checkpoint and continue toward the original 100-epoch limit.
if [[ -s "$FINAL_MODEL" ]]; then
  echo "Existing final PolarMACE model found; recovery is not needed."
  exit 0
fi

python -c 'import torch; assert torch.cuda.is_available(); print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu", torch.cuda.get_device_name(0))'
mace_run_train \
  --name="$MODEL_ID" \
  --model=PolarMACE \
  --train_file="$CAMPAIGN_ROOT/data/train.xyz" \
  --valid_file="$CAMPAIGN_ROOT/data/valid.xyz" \
  --energy_key=REF_energy \
  --forces_key=REF_forces \
  --E0s=average \
  --total_charge_key=total_charge \
  --total_spin_key=total_spin \
  --foundation_model="$CAMPAIGN_ROOT/models/reference/MACE-POLAR-1-M.model" \
  --lr=0.0001 \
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
  --seed=42 \
  --save_cpu \
  --restart_latest \
  --work_dir="$RUN_DIR" \
  --model_dir="$RUN_DIR" \
  --checkpoints_dir="$RUN_DIR/checkpoints" \
  --log_dir="$RUN_DIR/logs" \
  --results_dir="$RUN_DIR/results"
