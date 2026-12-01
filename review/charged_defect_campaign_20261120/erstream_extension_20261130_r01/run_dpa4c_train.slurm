#!/usr/bin/env bash
#SBATCH --job-name=dpa4c-c1-fit
#SBATCH --partition=l40s
#SBATCH --account=pclancy3_gpu
#SBATCH --qos=qos_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --array=0-1%2
#SBATCH --output=/scratch16/pclancy3/ycao73/erstream_chargebench_20261130_r01/logs/dpa-train-%A_%a.out
#SBATCH --error=/scratch16/pclancy3/ycao73/erstream_chargebench_20261130_r01/logs/dpa-train-%A_%a.err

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
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export WARP_CACHE_PATH="$ROOT/warp_cache/${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$WARP_CACHE_PATH"

python - <<'PY'
import torch
import warp
import deepmd
import deepmd_lr
import importlib.metadata
from nvalchemiops.torch.interactions.electrostatics.pme import particle_mesh_ewald
from deepmd.pt_expt.descriptor.dpa4c import DescrptDPA4C

warp.init()
if not torch.cuda.is_available():
    raise RuntimeError("DPA4C-ER requires an allocated CUDA device")
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("gpu", torch.cuda.get_device_name(0))
print("deepmd", importlib.metadata.version("deepmd-kit"), "deepmd_lr", deepmd_lr.__file__)
print("DPA4C descriptor and PME imports: available")
PY

for split in train valid test; do
  for label in energy force; do
    [[ -s "$ROOT/data/dpa4c/$split/set.000/${label}.npy" ]] || {
      echo "DPA4C data conversion is incomplete: missing $split/$label.npy" >&2
      exit 2
    }
  done
done

case "${SLURM_ARRAY_TASK_ID}" in
  0) SEED=42 ;;
  1) SEED=43 ;;
  *) echo "Unknown task id ${SLURM_ARRAY_TASK_ID}" >&2; exit 2 ;;
esac
RUN_DIR="$ROOT/runs/dpa4c_er_seed${SEED}"
mkdir -p "$RUN_DIR"
python "$ROOT/project/configure_dpa4c.py" \
  --template "$ROOT/src/deepmd-lr/examples/01-bulk/input.json" \
  --output "$RUN_DIR/input.json" \
  --data-dir "$ROOT/data/dpa4c" \
  --seed "$SEED"
cd "$RUN_DIR"
dp --pt-expt train input.json
sha256sum model_ema.ckpt.pt > checkpoint.sha256
date -u +%FT%TZ > completed_utc.txt
