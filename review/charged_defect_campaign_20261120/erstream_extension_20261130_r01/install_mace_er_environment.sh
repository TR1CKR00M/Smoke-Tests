#!/usr/bin/env bash
set -euo pipefail

ROOT=/scratch16/pclancy3/ycao73/erstream_chargebench_20261130_r01
SRC="$ROOT/src/mace-er"
ENV="$ROOT/envs/mace-er"

if ! type module >/dev/null 2>&1; then
  set +u
  source /etc/profile.d/modules.sh
  set -u
fi
module load python/3.11.9 cuda/12.6.1
python -m venv "$ENV"
source "$ENV/bin/activate"
export PYTHONNOUSERSITE=1
python -m pip install --upgrade 'pip==25.3' 'setuptools==80.9.0'
python -m pip install --index-url=https://download.pytorch.org/whl/cu128 'torch==2.8.0'
python -m pip install 'mace-torch==0.3.15' 'nvalchemi-toolkit-ops==0.5.0' 'warp-lang==1.17.0'
python -m pip install --no-deps --no-build-isolation -e "$SRC"

python - <<'PY'
import importlib.metadata as md
import json
import torch
from pathlib import Path

packages = ("torch", "mace-torch", "mace-er", "nvalchemi-toolkit-ops", "warp-lang", "ase", "e3nn")
versions = {}
for name in packages:
    try:
        versions[name] = md.version(name)
    except md.PackageNotFoundError:
        versions[name] = None
receipt = {
    "versions": versions,
    "torch_cuda": torch.version.cuda,
}
out = Path("/scratch16/pclancy3/ycao73/erstream_chargebench_20261130_r01/environment_mace_er.json")
out.write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(receipt, indent=2))
PY
