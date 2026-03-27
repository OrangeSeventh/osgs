#!/usr/bin/env bash
# Lambda 消融：虚拟深度权重 0.01 / 0.05 / 0.1
# 固定 init_method=nearest_point，只变 lambda_virtual_depth
set -euo pipefail

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLFF_ROOT="${SRC_DIR}/../nerf_llff_data"
OUTPUT_ROOT="${SRC_DIR}/../output/ablation_lambda"

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.9}"
export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"

SCENES=(fern flower fortress horns leaves orchids room trex)
RESOLUTION=8
N_SPARSE=3

LAMBDAS=(0 0.01 0.05 0.1)

cd "${SRC_DIR}"

for LAMBDA in "${LAMBDAS[@]}"; do
  CFG_NAME="vd_${LAMBDA}"

  echo ""
  echo "############################################"
  echo "  lambda_virtual_depth=${LAMBDA}"
  echo "############################################"

  for scene in "${SCENES[@]}"; do
    model_path="${OUTPUT_ROOT}/${CFG_NAME}/${scene}_n${N_SPARSE}_r${RESOLUTION}_eval"
    result_json="${model_path}/results.json"

    if [[ -f "${result_json}" ]]; then
      echo "[skip] ${CFG_NAME} ${scene}"
      continue
    fi

    echo "[run] ${CFG_NAME} ${scene}"
    mkdir -p "${model_path}"

    uv run python train.py \
      -s "${LLFF_ROOT}/${scene}" \
      -m "${model_path}" \
      --mvs_config ./mvs_modules/configs/config_mvsformer.json \
      --n_sparse "${N_SPARSE}" \
      -r "${RESOLUTION}" --eval \
      --init_method nearest_point \
      --init_iterations 1000 --iterations 2000 \
      --lambda_real_depth 0 --lambda_render_match 0 \
      --lambda_virtual_depth "${LAMBDA}" \
      --init_use_original_loss

    uv run python render.py \
      -s "${LLFF_ROOT}/${scene}" \
      -m "${model_path}" \
      --n_sparse "${N_SPARSE}"

    uv run python metrics.py \
      -m "${model_path}"
  done
done

# ========== 汇总 ==========
echo ""
echo "================================================================="
echo "  Lambda Ablation (n=${N_SPARSE}, r=${RESOLUTION})"
echo "================================================================="
echo ""
printf "| %-15s | %8s | %8s | %8s |\n" "lambda" "PSNR" "SSIM" "LPIPS"
printf "|%-17s|%-10s|%-10s|%-10s|\n" "-----------------" "----------" "----------" "----------"

for LAMBDA in "${LAMBDAS[@]}"; do
  CFG_NAME="vd_${LAMBDA}"
  psnr_sum=0; ssim_sum=0; lpips_sum=0; count=0
  for scene in "${SCENES[@]}"; do
    rj="${OUTPUT_ROOT}/${CFG_NAME}/${scene}_n${N_SPARSE}_r${RESOLUTION}_eval/results.json"
    if [[ -f "${rj}" ]]; then
      psnr_sum=$(python3 -c "import json; d=json.load(open('${rj}')); k=list(d.keys())[0]; print(${psnr_sum}+d[k]['PSNR'])")
      ssim_sum=$(python3 -c "import json; d=json.load(open('${rj}')); k=list(d.keys())[0]; print(${ssim_sum}+d[k]['SSIM'])")
      lpips_sum=$(python3 -c "import json; d=json.load(open('${rj}')); k=list(d.keys())[0]; print(${lpips_sum}+d[k]['LPIPS'])")
      count=$((count + 1))
    fi
  done
  if [[ ${count} -eq 8 ]]; then
    printf "| %-15s | %8s | %8s | %8s |\n" \
      "${LAMBDA}" \
      "$(python3 -c "print(f'{${psnr_sum}/8:.2f}')")" \
      "$(python3 -c "print(f'{${ssim_sum}/8:.4f}')")" \
      "$(python3 -c "print(f'{${lpips_sum}/8:.4f}')")"
  else
    printf "| %-15s | %8s | %8s | %8s | (%d/8)\n" "${LAMBDA}" "---" "---" "---" "${count}"
  fi
done
echo "================================================================="
