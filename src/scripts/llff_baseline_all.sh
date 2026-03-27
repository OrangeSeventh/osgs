#!/usr/bin/env bash
# 完整复刻师兄原版行为，跑全部 8 个 LLFF 场景
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLFF_ROOT="${1:-/home/xy3/proj/cjf-bs/nerf_llff_data}"
OUTPUT_ROOT="${2:-/home/xy3/proj/cjf-bs/output/llff_baseline_test}"

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.9}"
export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"

mkdir -p "${OUTPUT_ROOT}"
cd "${ROOT_DIR}"

SCENES=(fern flower fortress horns leaves orchids room trex)
N_SPARSE=3
RESOLUTION=8

for scene in "${SCENES[@]}"; do
  model_path="${OUTPUT_ROOT}/${scene}_n${N_SPARSE}_r${RESOLUTION}_eval"
  result_json="${model_path}/results.json"

  if [[ -f "${result_json}" ]]; then
    echo "[skip] ${scene} -> results.json exists"
    continue
  fi

  echo "====== [baseline] ${scene} n=${N_SPARSE} r=${RESOLUTION} ======"

  uv run python train.py \
    -s "${LLFF_ROOT}/${scene}" \
    -m "${model_path}" \
    --mvs_config ./mvs_modules/configs/config_mvsformer.json \
    --n_sparse "${N_SPARSE}" \
    -r "${RESOLUTION}" --eval \
    --lambda_real_depth 0 \
    --lambda_render_match 0 \
    --lambda_virtual_depth 0.01 \
    --init_use_original_loss

  uv run python render.py \
    -s "${LLFF_ROOT}/${scene}" \
    -m "${model_path}" \
    --n_sparse "${N_SPARSE}"

  uv run python metrics.py \
    -m "${model_path}"

  echo "====== [done] ${scene} ======"
  cat "${result_json}" 2>/dev/null || echo "(no results.json)"
done

echo ""
echo "========== ALL RESULTS =========="
for scene in "${SCENES[@]}"; do
  result_json="${OUTPUT_ROOT}/${scene}_n${N_SPARSE}_r${RESOLUTION}_eval/results.json"
  if [[ -f "${result_json}" ]]; then
    echo "--- ${scene} ---"
    cat "${result_json}"
  fi
done
