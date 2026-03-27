#!/usr/bin/env bash
# 5K+6K 配置：5000 init 迭代 + 6000 main 训练迭代，共 11K
# 对齐师兄 Ours-11K（5k+6k）行
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLFF_ROOT="${1:-/home/xy3/proj/cjf-bs/nerf_llff_data}"
OUTPUT_ROOT="${2:-/home/xy3/proj/cjf-bs/output/llff_5k6k}"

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

  echo "====== [5K+6K] ${scene} n=${N_SPARSE} r=${RESOLUTION} ======"

  uv run python train.py \
    -s "${LLFF_ROOT}/${scene}" \
    -m "${model_path}" \
    --mvs_config ./mvs_modules/configs/config_mvsformer.json \
    --n_sparse "${N_SPARSE}" \
    -r "${RESOLUTION}" --eval \
    --init_iterations 5000 \
    --iterations 6000 \
    --lambda_real_depth 0 \
    --lambda_render_match 0 \
    --lambda_virtual_depth 0.01 \
    --init_use_original_loss \
    --test_iterations 1000 2000 3000 4000 5000 6000 \
    --save_iterations 6000

  uv run python render.py \
    -s "${LLFF_ROOT}/${scene}" \
    -m "${model_path}" \
    --n_sparse "${N_SPARSE}"

  uv run python metrics.py \
    -m "${model_path}"

  echo "--- ${scene} ---"
  cat "${result_json}" 2>/dev/null || echo "(no results.json)"
done

# ========== 汇总所有结果 ==========
echo ""
echo "=========================================="
echo "  LLFF 5K+6K Results (n_sparse=3, r=8)"
echo "=========================================="

psnr_sum=0; ssim_sum=0; lpips_sum=0; avg_sum=0; count=0

for scene in "${SCENES[@]}"; do
  result_json="${OUTPUT_ROOT}/${scene}_n${N_SPARSE}_r${RESOLUTION}_eval/results.json"
  if [[ -f "${result_json}" ]]; then
    psnr=$(python3 -c "import json; d=json.load(open('${result_json}')); k=list(d.keys())[0]; print(d[k]['PSNR'])")
    ssim=$(python3 -c "import json; d=json.load(open('${result_json}')); k=list(d.keys())[0]; print(d[k]['SSIM'])")
    lpips=$(python3 -c "import json; d=json.load(open('${result_json}')); k=list(d.keys())[0]; print(d[k]['LPIPS'])")
    avg=$(python3 -c "import json; d=json.load(open('${result_json}')); k=list(d.keys())[0]; print(d[k].get('AVG', 'N/A'))")
    printf "%-10s  PSNR: %6.2f  SSIM: %.4f  LPIPS: %.4f  AVG: %s\n" "${scene}" "${psnr}" "${ssim}" "${lpips}" "${avg}"
    psnr_sum=$(python3 -c "print(${psnr_sum} + ${psnr})")
    ssim_sum=$(python3 -c "print(${ssim_sum} + ${ssim})")
    lpips_sum=$(python3 -c "print(${lpips_sum} + ${lpips})")
    if [[ "${avg}" != "N/A" ]]; then
      avg_sum=$(python3 -c "print(${avg_sum} + ${avg})")
    fi
    count=$((count + 1))
  else
    printf "%-10s  (no results)\n" "${scene}"
  fi
done

echo "------------------------------------------"
if [[ ${count} -gt 0 ]]; then
  printf "%-10s  PSNR: %6.2f  SSIM: %.4f  LPIPS: %.4f  AVG: %.4f\n" \
    "AVERAGE" \
    "$(python3 -c "print(${psnr_sum}/${count})")" \
    "$(python3 -c "print(${ssim_sum}/${count})")" \
    "$(python3 -c "print(${lpips_sum}/${count})")" \
    "$(python3 -c "print(${avg_sum}/${count})")"
fi
echo "=========================================="
