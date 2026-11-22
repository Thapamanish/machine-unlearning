#!/usr/bin/env bash
# Invoke the isolated interpreter with its own CUDA libraries discoverable.
set -euo pipefail
cd "$(dirname "$0")/.."
TF_ENV_PREFIX="$PWD/.conda/cy632-tf215"
TF_PYTHON="$TF_ENV_PREFIX/bin/python"
TF_CUDA_LIBS="$("$TF_PYTHON" - <<'PY'
from pathlib import Path
import site
paths = []
for directory in site.getsitepackages():
    paths.extend(str(p) for p in sorted((Path(directory)/'nvidia').glob('*/lib')) if p.is_dir())
print(':'.join(paths))
PY
)"
export LD_LIBRARY_PATH="$TF_CUDA_LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$TF_ENV_PREFIX/bin:$PATH"
export PYTHONUNBUFFERED=1
export TF_CPP_MIN_LOG_LEVEL=2
export TF_NUM_INTRAOP_THREADS=2
export TF_NUM_INTEROP_THREADS=2
export OMP_NUM_THREADS=2
export MPLBACKEND=Agg
exec "$TF_PYTHON" "$@"
