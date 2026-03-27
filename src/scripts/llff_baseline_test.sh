#!/usr/bin/env bash
# 完整复刻师兄 sxproj/ours 原版行为的验证脚本
# 关闭 src 新增的所有 loss，使用原版 init 匹配损失逻辑
#
# 关键参数说明：
#   --lambda_real_depth 0        关闭训练视角深度监督（原版没有）
#   --lambda_render_match 0      关闭 render match loss（原版注释掉了）
#   --lambda_virtual_depth 0.01  保持虚拟视角深度（原版 0.01 硬编码）
#   --init_use_original_loss     使用原版init匹配损失（绝对误差+solve+简单mean）
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLFF_ROOT="${1:-/home/xy3/proj/cjf-bs/nerf_llff_data}"
OUTPUT_ROOT="${2:-/home/xy3/proj/cjf-bs/output/llff_baseline_test}"

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.9}"
export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"

mkdir -p "${OUTPUT_ROOT}"
cd "${ROOT_DIR}"

# 先跑 trex 单场景验证，3 views + r8（和师兄原版脚本一致）
SCENES=(trex)
N_SPARSE=3
RESOLUTION=8

for scene in "${SCENES[@]}"; do
  model_path="${OUTPUT_ROOT}/${scene}_n${N_SPARSE}_r${RESOLUTION}_eval"

  echo "====== [baseline test] ${scene} n=${N_SPARSE} r=${RESOLUTION} ======"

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
  cat "${model_path}/results.json" 2>/dev/null || echo "(no results.json)"
done
