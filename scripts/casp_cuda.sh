#!/usr/bin/env bash
set -eu

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
python=${PROTEINLAB_PYTHON:-"$repo/.venv/bin/python"}
casp_store=/mnt/proteinlab-ssd/.local/casp-cuda
casp_packages=$casp_store/packages

if [[ $# == 0 ]]; then
  echo "Usage: $0 --install | COMMAND [ARG ...]" >&2
  exit 2
fi

PYTHONDONTWRITEBYTECODE=1 "$python" - "$casp_store" <<'PY'
from pathlib import Path
from sys import argv

from proteinlab.engine.scientific_storage import require_scientific_storage

require_scientific_storage(Path(argv[1]))
PY

mkdir -p -- "$casp_store"/{packages,pip-cache,tmp,kernel-cache}
if [[ $1 == --install ]]; then
  TMPDIR="$casp_store/tmp" PIP_CACHE_DIR="$casp_store/pip-cache" \
    "$python" -m pip install --disable-pip-version-check --no-deps --target "$casp_packages" \
    'cupy-cuda12x==14.2.0' 'cuda-pathfinder==1.3.4' \
    'nvidia-cuda-runtime-cu12==12.9.79' 'nvidia-cuda-nvrtc-cu12==12.9.86'
  exit
fi

export PYTHONPATH="$casp_packages${PYTHONPATH:+:$PYTHONPATH}"
export CUPY_CACHE_DIR="$casp_store/kernel-cache"
export CUDA_CACHE_PATH="$casp_store/kernel-cache"
export CUDA_PATH="$casp_packages/nvidia/cuda_runtime"
export LD_LIBRARY_PATH="$casp_packages/nvidia/cuda_nvrtc/lib:$CUDA_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TMPDIR="$casp_store/tmp"
exec "$@"
