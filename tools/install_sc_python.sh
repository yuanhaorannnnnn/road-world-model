#!/usr/bin/env bash
# Install the Python utilities used by StreetCrafter's inference path.
# The caller creates the Conda environment with the project's PyTorch/CUDA pair.
set -euo pipefail

python_bin=${1:?Usage: install_sc_python.sh /path/to/conda/env/bin/python}
export PYTHONNOUSERSITE=1

"$python_bin" -m pip install \
    numpy==1.26.4 torch==2.4.0 \
    bidict==0.23.1 plyfile==1.0.3 roma==1.5.4 \
    opencv-python-headless==4.10.0.84 imageio==2.37.0 PyYAML==6.0.3 \
    tqdm==4.67.1 pdbr==0.8.9 ujson==5.10.0 ruamel.yaml==0.18.10

# EasyVolcap also declares training and viewer dependencies. Its SC imports
# only use the console, timer and math utilities, whose dependencies are above.
revision=e72da764ed7e88d0e4ab61e8d9071d465a951a4b
if ! "$python_bin" - "$revision" <<'PYREV'
import json
import sys
from importlib.metadata import PackageNotFoundError, distribution

try:
    source = json.loads(distribution("easyvolcap").read_text("direct_url.json") or "{}")
except PackageNotFoundError:
    source = {}
sys.exit(source.get("vcs_info", {}).get("commit_id") != sys.argv[1])
PYREV
then
    "$python_bin" -m pip install --no-deps --force-reinstall "easyvolcap @ git+https://github.com/yunzhiy/EasyVolcap.git@$revision"
fi
