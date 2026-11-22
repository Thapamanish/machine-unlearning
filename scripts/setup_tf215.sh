#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
TF_ENV_PREFIX="$PWD/.conda/cy632-tf215"
mkdir -p results/tf215_setup
df -h .
if [ ! -x "$TF_ENV_PREFIX/bin/python" ]; then
    conda create --yes --prefix "$TF_ENV_PREFIX" --override-channels \
        --channel conda-forge python=3.10 pip=24.3.1
fi
"$TF_ENV_PREFIX/bin/python" -m pip install --requirement requirements/tf215-pilot.txt
"$TF_ENV_PREFIX/bin/python" -m pip check
"$TF_ENV_PREFIX/bin/python" -m pip freeze > results/tf215_setup/requirements-freeze.txt
bash scripts/fetch_upstream.sh
