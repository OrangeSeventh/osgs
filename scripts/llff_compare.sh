#!/usr/bin/env bash
# 完整对比脚本：SCGaussian vs Ours（src baseline参数）
# 两组配置：1K+2K 和 5K+6K，8个LLFF场景
set -euo pipefail

HOME_DIR="/home/edsdd2"
PROJECT="${HOME_DIR}/proj/cjf-bs"
LLFF_ROOT="${PROJECT}/nerf_llff_data"
OUTPUT_ROOT="${PROJECT}/output/compare"
SRC_DIR="${PROJECT}/src"
SCG_DIR="${PROJECT}/repo/SCGaussian"
PYTHON="${SRC_DIR}/.venv/bin/python"

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.9}"
export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"

SCENES=(fern flower fortress horns leaves orchids room trex)
RESOLUTION=8
CONFIGS=("1000 2000" "5000 6000")
CONFIG_NAMES=("1k2k" "5k6k")

mkdir -p "${OUTPUT_ROOT}"

########################################
# 1. SCGaussian
########################################
echo "================================================"
echo "  PART 1: SCGaussian"
echo "================================================"

cd "${SCG_DIR}"
export PYTHONPATH="${SCG_DIR}/_mock:${SCG_DIR}"

for cfg_idx in 0 1; do
  read -r INIT_ITERS TRAIN_ITERS <<< "${CONFIGS[$cfg_idx]}"
  CFG_NAME="${CONFIG_NAMES[$cfg_idx]}"

  for scene in "${SCENES[@]}"; do
    model_path="${OUTPUT_ROOT}/scg_${CFG_NAME}/${scene}_r${RESOLUTION}_eval"
    result_json="${model_path}/results.json"

    if [[ -f "${result_json}" ]]; then
      echo "[skip] SCG ${CFG_NAME} ${scene}"
      continue
    fi

    echo "[run] SCG ${CFG_NAME} ${scene}"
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

########################################
# 2. Ours (src baseline参数)
########################################
echo ""
echo "================================================"
echo "  PART 2: Ours (baseline参数)"
echo "================================================"

cd "${SRC_DIR}"
unset PYTHONPATH

for cfg_idx in 0 1; do
  read -r INIT_ITERS TRAIN_ITERS <<< "${CONFIGS[$cfg_idx]}"
  CFG_NAME="${CONFIG_NAMES[$cfg_idx]}"

  for scene in "${SCENES[@]}"; do
    model_path="${OUTPUT_ROOT}/ours_${CFG_NAME}/${scene}_r${RESOLUTION}_eval"
    result_json="${model_path}/results.json"

    if [[ -f "${result_json}" ]]; then
      echo "[skip] Ours ${CFG_NAME} ${scene}"
      continue
    fi

    echo "[run] Ours ${CFG_NAME} ${scene}"
    mkdir -p "${model_path}"

    uv run python train.py \
      -s "${LLFF_ROOT}/${scene}" \
      -m "${model_path}" \
      --mvs_config ./mvs_modules/configs/config_mvsformer.json \
      --n_sparse 3 \
      -r "${RESOLUTION}" --eval \
      --init_iterations "${INIT_ITERS}" \
      --iterations "${TRAIN_ITERS}" \
      --lambda_real_depth 0 \
      --lambda_render_match 0 \
      --lambda_virtual_depth 0.01 \
      --init_use_original_loss

    uv run python render.py \
      -s "${LLFF_ROOT}/${scene}" \
      -m "${model_path}" \
      --n_sparse 3

    uv run python metrics.py \
      -m "${model_path}"
  done
done

########################################
# 3. 汇总对比
########################################
echo ""
echo "================================================================="
echo "  LLFF Comparison (n_sparse=3, r=8)"
echo "================================================================="

# 每个场景详细结果
for cfg_idx in 0 1; do
  CFG_NAME="${CONFIG_NAMES[$cfg_idx]}"
  read -r INIT_ITERS TRAIN_ITERS <<< "${CONFIGS[$cfg_idx]}"
  echo ""
  echo "--- ${CFG_NAME} (init=${INIT_ITERS} + train=${TRAIN_ITERS}) ---"
  printf "| %-10s | %10s | %10s | %10s | %10s |\n" "Scene" "SCG PSNR" "Ours PSNR" "SCG SSIM" "Ours SSIM"
  printf "|%-12s|%-12s|%-12s|%-12s|%-12s|\n" "------------" "------------" "------------" "------------" "------------"

  for scene in "${SCENES[@]}"; do
    scg_rj="${OUTPUT_ROOT}/scg_${CFG_NAME}/${scene}_r${RESOLUTION}_eval/results.json"
    ours_rj="${OUTPUT_ROOT}/ours_${CFG_NAME}/${scene}_r${RESOLUTION}_eval/results.json"
    scg_p="---"; scg_s="---"; ours_p="---"; ours_s="---"
    if [[ -f "${scg_rj}" ]]; then
      scg_p=$(python3 -c "import json; d=json.load(open('${scg_rj}')); k=list(d.keys())[0]; print(f\"{d[k]['PSNR']:.2f}\")")
      scg_s=$(python3 -c "import json; d=json.load(open('${scg_rj}')); k=list(d.keys())[0]; print(f\"{d[k]['SSIM']:.4f}\")")
    fi
    if [[ -f "${ours_rj}" ]]; then
      ours_p=$(python3 -c "import json; d=json.load(open('${ours_rj}')); k=list(d.keys())[0]; print(f\"{d[k]['PSNR']:.2f}\")")
      ours_s=$(python3 -c "import json; d=json.load(open('${ours_rj}')); k=list(d.keys())[0]; print(f\"{d[k]['SSIM']:.4f}\")")
    fi
    printf "| %-10s | %10s | %10s | %10s | %10s |\n" "${scene}" "${scg_p}" "${ours_p}" "${scg_s}" "${ours_s}"
  done
done

# 平均值汇总
echo ""
echo "--- Average Summary ---"
printf "| %-25s | %8s | %8s | %8s |\n" "Method" "PSNR↑" "SSIM↑" "LPIPS↓"
printf "|%-27s|%-10s|%-10s|%-10s|\n" "---------------------------" "----------" "----------" "----------"
printf "| %-25s | %8s | %8s | %8s |\n" "SCGaussian paper" "20.77" "0.705" "0.218"

for cfg_idx in 0 1; do
  CFG_NAME="${CONFIG_NAMES[$cfg_idx]}"
  for method in "scg" "ours"; do
    psnr_sum=0; ssim_sum=0; lpips_sum=0; count=0
    for scene in "${SCENES[@]}"; do
      rj="${OUTPUT_ROOT}/${method}_${CFG_NAME}/${scene}_r${RESOLUTION}_eval/results.json"
      if [[ -f "${rj}" ]]; then
        psnr_sum=$(python3 -c "import json; d=json.load(open('${rj}')); k=list(d.keys())[0]; print(${psnr_sum} + d[k]['PSNR'])")
        ssim_sum=$(python3 -c "import json; d=json.load(open('${rj}')); k=list(d.keys())[0]; print(${ssim_sum} + d[k]['SSIM'])")
        lpips_sum=$(python3 -c "import json; d=json.load(open('${rj}')); k=list(d.keys())[0]; print(${lpips_sum} + d[k]['LPIPS'])")
        count=$((count + 1))
      fi
    done
    if [[ ${method} == "scg" ]]; then
      label="SCG ${CFG_NAME} (reproduced)"
    else
      label="Ours ${CFG_NAME}"
    fi
    if [[ ${count} -eq 8 ]]; then
      printf "| %-25s | %8s | %8s | %8s |\n" \
        "${label}" \
        "$(python3 -c "print(f'{${psnr_sum}/8:.2f}')")" \
        "$(python3 -c "print(f'{${ssim_sum}/8:.4f}')")" \
        "$(python3 -c "print(f'{${lpips_sum}/8:.4f}')")"
    else
      printf "| %-25s | %8s | %8s | %8s | (%d/8)\n" "${label}" "---" "---" "---" "${count}"
    fi
  done
done
echo "================================================================="
