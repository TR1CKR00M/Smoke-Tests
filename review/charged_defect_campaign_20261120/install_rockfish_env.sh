#!/usr/bin/env bash
set -euo pipefail

CAMPAIGN_ROOT=/scratch16/pclancy3/ycao73/charged_defect_lr_20261120_r01
SRC="$CAMPAIGN_ROOT/src"
ENV="$CAMPAIGN_ROOT/envs/mace"

if ! type module >/dev/null 2>&1; then
  source /etc/profile.d/modules.sh
fi
module load python/3.11.9 pytorch/2.4.1
python -m venv --system-site-packages "$ENV"
source "$ENV/bin/activate"
export PYTHONNOUSERSITE=1
python -m pip --version
python -m pip install 'packaging==25.0'
python -m pip install 'setuptools==80.9.0'
python -m pip install \
  --index-url=https://download.pytorch.org/whl/cu124 \
  'torch==2.5.1' \
  'torchvision==0.20.1'
python -m pip install \
  'ase==3.29.0' \
  'e3nn==0.4.4' \
  'torch-ema==0.3' \
  'prettytable==3.18.0' \
  'matscipy==1.2.0' \
  'h5py==3.16.0' \
  'torchmetrics==1.9.0' \
  'python-hostlist' \
  'configargparse' \
  'GitPython' \
  'PyYAML' \
  'tqdm' \
  'lmdb' \
  'orjson' \
  'opt-einsum' \
  'matplotlib' \
  'pandas'
python -m pip install --no-deps --no-build-isolation -e "$SRC/mace"
python -m pip install --no-deps --no-build-isolation -e "$SRC/les"
python -m pip install --no-deps --no-build-isolation -e "$SRC/graph_electrostatics"

python - <<'PY'
import importlib.metadata as md
import torch
import mace
import les
import graph_longrange
from mace.modules.extensions import MACELES, PolarMACE

print("python packages:")
for name in ("torch", "mace-torch", "les", "graph-longrange", "ase", "e3nn"):
    try:
        print(name, md.version(name))
    except md.PackageNotFoundError:
        print(name, "distribution metadata missing")
print("torch cuda build", torch.version.cuda)
print("cuda visible on login", torch.cuda.is_available())
print("MACELES", MACELES.__name__, "PolarMACE", PolarMACE.__name__)
print("mace path", mace.__file__)
print("les path", les.__file__)
print("graph_longrange path", graph_longrange.__file__)
PY
