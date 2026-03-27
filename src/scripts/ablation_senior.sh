#!/usr/bin/env bash
# 2x2 消融：学长两项技术（Init最近点 × 虚拟深度）
# A: SCG baseline (scg init, no virtual)
# B: 只 Init 最近点 (nearest_point init, no virtual)
# C: 只虚拟深度 (scg init, virtual=0.01)
# D: 两个都开 (nearest_point init, virtual=0.01)
set -euo pipefail

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLFF_ROOT="${SRC_DIR}/../nerf_llff_data"
OUTPUT_ROOT="${SRC_DIR}/../output/ablation_senior"

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.9}"
export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"

SCENES=(fern flower fortress horns leaves orchids room trex)
RESOLUTION=8
N_SPARSE=3
INIT_ITERS=1000
TRAIN_ITERS=2000

# 4 组配置: name init_method lambda_virtual_depth
CONFIGS=(
  "A_scg_baseline          scg             0"
  "B_only_init             nearest_point   0"
  "C_only_virtual          scg             0.01"
  "D_both                  nearest_point   0.01"
)

cd "${SRC_DIR}"

for cfg_line in "${CONFIGS[@]}"; do
  read -r CFG_NAME INIT_METHOD LAMBDA_VD <<< "${cfg_line}"

  echo ""
  echo "############################################"
  echo "  ${CFG_NAME} (init=${INIT_METHOD}, vd=${LAMBDA_VD})"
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
      --init_method "${INIT_METHOD}" \
      --init_iterations "${INIT_ITERS}" \
      --iterations "${TRAIN_ITERS}" \
      --lambda_real_depth 0 \
      --lambda_render_match 0 \
      --lambda_virtual_depth "${LAMBDA_VD}" \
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
echo "  Ablation: Senior's Two Techniques (n=${N_SPARSE}, r=${RESOLUTION})"
echo "================================================================="
echo ""
printf "| %-25s | %8s | %8s | %8s |\n" "Config" "PSNR" "SSIM" "LPIPS"
printf "|%-27s|%-10s|%-10s|%-10s|\n" "---------------------------" "----------" "----------" "----------"

for cfg_line in "${CONFIGS[@]}"; do
  read -r CFG_NAME _ _ <<< "${cfg_line}"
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
    printf "| %-25s | %8s | %8s | %8s |\n" \
      "${CFG_NAME}" \
      "$(python3 -c "print(f'{${psnr_sum}/8:.2f}')")" \
      "$(python3 -c "print(f'{${ssim_sum}/8:.4f}')")" \
      "$(python3 -c "print(f'{${lpips_sum}/8:.4f}')")"
  else
    printf "| %-25s | %8s | %8s | %8s | (%d/8)\n" "${CFG_NAME}" "---" "---" "---" "${count}"
  fi
done
echo "================================================================="

# 场景级明细
for cfg_line in "${CONFIGS[@]}"; do
  read -r CFG_NAME _ _ <<< "${cfg_line}"
  echo ""
  echo "--- ${CFG_NAME} ---"
  for scene in "${SCENES[@]}"; do
    rj="${OUTPUT_ROOT}/${CFG_NAME}/${scene}_n${N_SPARSE}_r${RESOLUTION}_eval/results.json"
    if [[ -f "${rj}" ]]; then
      python3 -c "import json; d=json.load(open('${rj}')); k=list(d.keys())[0]; print(f'  {\"${scene}\":<10} PSNR:{d[k][\"PSNR\"]:6.2f}  SSIM:{d[k][\"SSIM\"]:.4f}  LPIPS:{d[k][\"LPIPS\"]:.4f}')"
    else
      echo "  ${scene}  (missing)"
    fi
  done
done
