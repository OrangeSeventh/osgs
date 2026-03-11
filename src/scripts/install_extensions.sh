#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

if [[ -z "${CUDA_HOME:-}" ]]; then
  CUDA12_CANDIDATE="$(find /usr/local -maxdepth 1 -type d -name 'cuda-12*' | sort -V | tail -n 1 || true)"
  if [[ -n "${CUDA12_CANDIDATE}" ]]; then
    export CUDA_HOME="${CUDA12_CANDIDATE}"
  fi
fi

if [[ -n "${CUDA_HOME:-}" ]]; then
  export PATH="${CUDA_HOME}/bin:${PATH}"
  export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
  echo "Using CUDA_HOME=${CUDA_HOME}"
fi

export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9}"
export MAX_JOBS="${MAX_JOBS:-8}"

uv pip install --no-build-isolation ./submodules/simple-knn
uv pip install --no-build-isolation ./submodules/diff-gaussian-rasterization
