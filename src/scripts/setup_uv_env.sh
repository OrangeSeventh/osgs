#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

echo "[1/5] Installing Python 3.10 via uv"
uv python install 3.10

echo "[2/5] Creating virtual environment"
uv venv --python 3.10 .venv

echo "[3/5] Syncing Python dependencies"
uv sync

echo "[4/5] Building CUDA extensions"
bash scripts/install_extensions.sh

echo "[5/5] Smoke testing critical imports"
uv run python - <<'PY'
import torch
print("torch:", torch.__version__, "cuda:", torch.version.cuda, "available:", torch.cuda.is_available())
import diff_gaussian_rasterization
import simple_knn._C
print("extensions: ok")
PY

echo "Environment is ready."
