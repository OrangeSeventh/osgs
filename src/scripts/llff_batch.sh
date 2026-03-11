#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLFF_ROOT="${1:-/home/xy3/proj/cjf-bs/nerf_llff_data}"
OUTPUT_ROOT="${2:-/home/xy3/proj/cjf-bs/output/llff_batch}"

SCENES=("${@:3}")
if [[ ${#SCENES[@]} -eq 0 ]]; then
  SCENES=(fern flower fortress horns leaves orchids room trex)
fi

N_SPARSE_LIST=(3 6 9)
RESOLUTION_LIST=(4 8)

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.9}"
export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"

mkdir -p "${OUTPUT_ROOT}"

cd "${ROOT_DIR}"

bash scripts/install_extensions.sh

for scene in "${SCENES[@]}"; do
  for n_sparse in "${N_SPARSE_LIST[@]}"; do
    for resolution in "${RESOLUTION_LIST[@]}"; do
      model_path="${OUTPUT_ROOT}/${scene}_n${n_sparse}_r${resolution}_eval"
      result_json="${model_path}/results.json"

      if [[ -f "${result_json}" ]]; then
        echo "[skip] ${scene} n=${n_sparse} r=${resolution} -> results.json exists"
        continue
      fi

      echo "[run] ${scene} n=${n_sparse} r=${resolution}"

      uv run python train.py \
        -s "${LLFF_ROOT}/${scene}" \
        -m "${model_path}" \
        --mvs_config ./mvs_modules/configs/config_mvsformer.json \
        --n_sparse "${n_sparse}" \
        -r "${resolution}" --eval

      uv run python render.py \
        -s "${LLFF_ROOT}/${scene}" \
        -m "${model_path}" \
        --n_sparse "${n_sparse}"

      uv run python metrics.py \
        -m "${model_path}"

      uv run python scripts/generate_llff_tables.py \
        --output-root "${OUTPUT_ROOT}" \
        --markdown "${OUTPUT_ROOT}/LLFF_BENCHMARK.md"
    done
  done
done

uv run python scripts/generate_llff_tables.py \
  --output-root "${OUTPUT_ROOT}" \
  --markdown "${OUTPUT_ROOT}/LLFF_BENCHMARK.md"
