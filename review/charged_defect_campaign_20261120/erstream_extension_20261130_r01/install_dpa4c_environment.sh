#!/usr/bin/env bash
set -euo pipefail

ROOT=/scratch16/pclancy3/ycao73/erstream_chargebench_20261130_r01
SRC="$ROOT/src/deepmd-lr"
ENV="$ROOT/envs/dpa4c-er"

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
python -m pip install --index-url=https://download.pytorch.org/whl/cu128 'torch==2.11.0'
python -m pip install \
  'deepmd-kit==3.2.0' \
  'e3nn==0.6.0' \
  'vesin[torch]' \
  'mpich==5.0.2' \
  'nvalchemi-toolkit-ops==0.5.0' \
  'warp-lang==1.17.0' \
  'dpdata>=0.2.7' \
  'ase==3.29.0'
python -m pip install --no-deps --no-build-isolation -e "$SRC"

python - <<'PY'
import importlib.metadata as md
import json
from pathlib import Path

packages = ("torch", "deepmd-kit", "deepmd-lr", "nvalchemi-toolkit-ops", "warp-lang", "ase", "e3nn", "dpdata", "mpich")
versions = {}
for name in packages:
    try:
        versions[name] = md.version(name)
    except md.PackageNotFoundError:
        versions[name] = None
receipt = {"versions": versions}
out = Path("/scratch16/pclancy3/ycao73/erstream_chargebench_20261130_r01/environment_dpa4c_er.json")
out.write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(receipt, indent=2))
PY
