#!/usr/bin/env bash
#SBATCH --job-name=cd-les-smoke
#SBATCH --partition=l40s
#SBATCH --account=pclancy3_gpu
#SBATCH --qos=qos_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch16/pclancy3/ycao73/charged_defect_lr_20261120_r01/logs/les-smoke-%j.out
#SBATCH --error=/scratch16/pclancy3/ycao73/charged_defect_lr_20261120_r01/logs/les-smoke-%j.err

set -euo pipefail
CAMPAIGN_ROOT=/scratch16/pclancy3/ycao73/charged_defect_lr_20261120_r01
if ! type module >/dev/null 2>&1; then
  source /etc/profile.d/modules.sh
fi
module load python/3.11.9 pytorch/2.4.1
source "$CAMPAIGN_ROOT/envs/mace/bin/activate"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1
cd "$CAMPAIGN_ROOT"

python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable in allocated job"; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'

mace_run_train \
  --name=les_q_conditioning_smoke_t251 \
  --model=MACELES \
  --train_file="$CAMPAIGN_ROOT/data/smoke_train.xyz" \
  --valid_file="$CAMPAIGN_ROOT/data/smoke_valid.xyz" \
  --energy_key=REF_energy \
  --forces_key=REF_forces \
  --E0s=average \
  --embedding_specs="{'total_charge': {'type': 'categorical', 'per': 'graph', 'num_classes': 5, 'emb_dim': 16, 'offset': 3}}" \
  --num_interactions=2 \
  --num_channels=16 \
  --correlation=2 \
  --max_ell=1 \
  --max_L=1 \
  --r_max=5.5 \
  --num_radial_basis=4 \
  --energy_weight=1 \
  --forces_weight=100 \
  --stress_weight=0 \
  --batch_size=1 \
  --valid_batch_size=1 \
  --max_num_epochs=1 \
  --patience=1 \
  --eval_interval=1 \
  --ema \
  --default_dtype=float32 \
  --device=cuda \
  --seed=42 \
  --save_cpu \
  --work_dir="$CAMPAIGN_ROOT/runs/les_q_conditioning_smoke_t251" \
  --model_dir="$CAMPAIGN_ROOT/runs/les_q_conditioning_smoke_t251" \
  --checkpoints_dir="$CAMPAIGN_ROOT/runs/les_q_conditioning_smoke_t251/checkpoints" \
  --log_dir="$CAMPAIGN_ROOT/runs/les_q_conditioning_smoke_t251/logs" \
  --results_dir="$CAMPAIGN_ROOT/runs/les_q_conditioning_smoke_t251/results"

python "$CAMPAIGN_ROOT/src/campaign/verify_les_smoke.py" \
  --model "$CAMPAIGN_ROOT/runs/les_q_conditioning_smoke_t251/les_q_conditioning_smoke_t251.model" \
  --structure "$CAMPAIGN_ROOT/data/smoke_valid.xyz" \
  --output "$CAMPAIGN_ROOT/runs/les_q_conditioning_smoke_t251/compatibility_audit.json"
