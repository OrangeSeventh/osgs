#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: bash scripts/llff_repro.sh <llff_root> <scene> [output_root] [n_sparse] [resolution]"
  exit 1
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLFF_ROOT="$1"
SCENE="$2"
OUTPUT_ROOT="${3:-${ROOT_DIR}/output}"
N_SPARSE="${4:-3}"
RESOLUTION="${5:-8}"

cd "${ROOT_DIR}"

SCENE_PATH="${LLFF_ROOT}/${SCENE}"
MODEL_PATH="${OUTPUT_ROOT}/${SCENE}_n${N_SPARSE}_r${RESOLUTION}_eval"

uv run python train.py \
  -s "${SCENE_PATH}" \
  -m "${MODEL_PATH}" \
  --mvs_config ./mvs_modules/configs/config_mvsformer.json \
  --n_sparse "${N_SPARSE}" \
  -r "${RESOLUTION}" --eval

uv run python render.py \
  -s "${SCENE_PATH}" \
  -m "${MODEL_PATH}" \
  --n_sparse "${N_SPARSE}"

uv run python metrics.py \
  -m "${MODEL_PATH}"
