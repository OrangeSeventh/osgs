#!/usr/bin/env bash
# 只跑 SCGaussian 1K+2K 和 5K+6K
set -euo pipefail

PROJECT="/home/xy3/proj/cjf-bs"
LLFF_ROOT="${PROJECT}/nerf_llff_data"
OUTPUT_ROOT="${PROJECT}/output/scg_benchmark"
SCG_DIR="${PROJECT}/repo/SCGaussian"
PYTHON="${PROJECT}/src/.venv/bin/python"

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.9}"
export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${SCG_DIR}/_mock:${SCG_DIR}"

mkdir -p "${OUTPUT_ROOT}"
cd "${SCG_DIR}"

SCENES=(fern flower fortress horns leaves orchids room trex)
RESOLUTION=8
CONFIGS=("1000 2000" "5000 6000")
CONFIG_NAMES=("1k2k" "5k6k")

for cfg_idx in 0 1; do
  read -r INIT_ITERS TRAIN_ITERS <<< "${CONFIGS[$cfg_idx]}"
  CFG_NAME="${CONFIG_NAMES[$cfg_idx]}"

  echo ""
  echo "############################################"
  echo "  SCGaussian ${CFG_NAME} (init=${INIT_ITERS} train=${TRAIN_ITERS})"
  echo "############################################"

  for scene in "${SCENES[@]}"; do
    model_path="${OUTPUT_ROOT}/${scene}_${CFG_NAME}_r${RESOLUTION}_eval"
    result_json="${model_path}/results.json"

    if [[ -f "${result_json}" ]]; then
      echo "[skip] ${scene} ${CFG_NAME}"
      continue
    fi

    echo "[run] ${scene} ${CFG_NAME}"
    mkdir -p "${model_path}"

    ${PYTHON} train_configurable.py \
      -s "${LLFF_ROOT}/${scene}" \
      -m "${model_path}" \
      -r "${RESOLUTION}" --eval \
      --init_iterations "${INIT_ITERS}" \
      --iterations "${TRAIN_ITERS}"

    ${PYTHON} render.py \
      -s "${LLFF_ROOT}/${scene}" \
      -m "${model_path}"

    ${PYTHON} metrics.py \
      -m "${model_path}"
  done
done

# ========== 汇总 ==========
echo ""
echo "================================================================="
echo "  SCGaussian LLFF Results (n_sparse=3, r=8)"
echo "================================================================="

for cfg_idx in 0 1; do
  CFG_NAME="${CONFIG_NAMES[$cfg_idx]}"
  echo ""
  echo "--- ${CFG_NAME} ---"

  psnr_sum=0; ssim_sum=0; lpips_sum=0; count=0

  for scene in "${SCENES[@]}"; do
    rj="${OUTPUT_ROOT}/${scene}_${CFG_NAME}_r${RESOLUTION}_eval/results.json"
    if [[ -f "${rj}" ]]; then
      psnr=$(python3 -c "import json; d=json.load(open('${rj}')); k=list(d.keys())[0]; print(f\"{d[k]['PSNR']:.2f}\")")
      ssim=$(python3 -c "import json; d=json.load(open('${rj}')); k=list(d.keys())[0]; print(f\"{d[k]['SSIM']:.4f}\")")
      lpips=$(python3 -c "import json; d=json.load(open('${rj}')); k=list(d.keys())[0]; print(f\"{d[k]['LPIPS']:.4f}\")")
      printf "%-10s  PSNR: %6s  SSIM: %s  LPIPS: %s\n" "${scene}" "${psnr}" "${ssim}" "${lpips}"
      psnr_sum=$(python3 -c "import json; d=json.load(open('${rj}')); k=list(d.keys())[0]; print(${psnr_sum}+d[k]['PSNR'])")
      ssim_sum=$(python3 -c "import json; d=json.load(open('${rj}')); k=list(d.keys())[0]; print(${ssim_sum}+d[k]['SSIM'])")
      lpips_sum=$(python3 -c "import json; d=json.load(open('${rj}')); k=list(d.keys())[0]; print(${lpips_sum}+d[k]['LPIPS'])")
      count=$((count + 1))
    else
      printf "%-10s  (no results)\n" "${scene}"
    fi
  done

  if [[ ${count} -gt 0 ]]; then
    echo "------------------------------------------"
    printf "%-10s  PSNR: %6s  SSIM: %s  LPIPS: %s\n" \
      "AVERAGE" \
      "$(python3 -c "print(f'{${psnr_sum}/${count}:.2f}')")" \
      "$(python3 -c "print(f'{${ssim_sum}/${count}:.4f}')")" \
      "$(python3 -c "print(f'{${lpips_sum}/${count}:.4f}')")"
  fi
done
echo "================================================================="
