#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLFF_ROOT="/home/xy3/proj/cjf-bs/nerf_llff_data"
OUTPUT_ROOT="/home/xy3/proj/cjf-bs/output/sxproj_step_benchmark"
SCENES=(fern flower fortress horns leaves orchids room trex)
EXPERIMENTS=(base3000 base8000)
RESOLUTION=8
N_SPARSE=3
MVS_CONFIG="./mvs_modules/configs/config_mvsformer.json"

usage() {
  cat <<'EOF'
用法:
  bash scripts/run_sxproj_step_benchmark.sh [选项]

说明:
  按师兄 baseline 口径测试 3-view, 1/8 resolution 的 LLFF 8 场景。
  `base3000` / `base8000` 只延长训练步数和 position lr 调度长度，
  不改损失权重，用来回答“更长训练能否超过 SCGaussian 论文 3-view”。

选项:
  --llff-root PATH        LLFF 数据根目录
  --output-root PATH      输出根目录
  --scenes "a b c"        覆盖默认场景，空格分隔
  --experiments "..."     选择实验子集: base3000 base8000
  --resolution INT        默认 8
  --n-sparse INT          默认 3
  -h, --help              显示帮助

示例:
  bash scripts/run_sxproj_step_benchmark.sh
  bash scripts/run_sxproj_step_benchmark.sh --experiments "base3000"
  bash scripts/run_sxproj_step_benchmark.sh --scenes "fern flower fortress horns leaves orchids room trex"
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --llff-root)
      LLFF_ROOT="$2"
      shift 2
      ;;
    --output-root)
      OUTPUT_ROOT="$2"
      shift 2
      ;;
    --scenes)
      read -r -a SCENES <<< "$2"
      shift 2
      ;;
    --experiments)
      read -r -a EXPERIMENTS <<< "$2"
      shift 2
      ;;
    --resolution)
      RESOLUTION="$2"
      shift 2
      ;;
    --n-sparse)
      N_SPARSE="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[error] 未知参数: $1" >&2
      usage
      exit 1
      ;;
  esac
done

if [[ ! -d "${LLFF_ROOT}" ]]; then
  echo "[error] LLFF 根目录不存在: ${LLFF_ROOT}" >&2
  exit 1
fi

mkdir -p "${OUTPUT_ROOT}"
LOG_DIR="${OUTPUT_ROOT}/logs"
mkdir -p "${LOG_DIR}"

cd "${ROOT_DIR}"

echo "[info] ROOT_DIR=${ROOT_DIR}"
echo "[info] LLFF_ROOT=${LLFF_ROOT}"
echo "[info] OUTPUT_ROOT=${OUTPUT_ROOT}"
echo "[info] SCENES=${SCENES[*]}"
echo "[info] EXPERIMENTS=${EXPERIMENTS[*]}"

bash scripts/install_extensions.sh

final_iter_for_exp() {
  local exp_name="$1"
  case "${exp_name}" in
    base3000)
      echo "3000"
      ;;
    base8000)
      echo "8000"
      ;;
    *)
      echo "[error] 未知实验名: ${exp_name}" >&2
      exit 1
      ;;
  esac
}

build_train_args() {
  local exp_name="$1"
  case "${exp_name}" in
    base3000)
      echo "--iterations 3000 --position_lr_max_steps 3000 --test_iterations 1000 2000 3000 --save_iterations 1000 2000"
      ;;
    base8000)
      echo "--iterations 8000 --position_lr_max_steps 8000 --test_iterations 1000 2000 3000 4000 5000 6000 7000 8000 --save_iterations 1000 2000 3000 4000 5000 6000 7000"
      ;;
    *)
      echo "[error] 未知实验名: ${exp_name}" >&2
      exit 1
      ;;
  esac
}

run_step() {
  local log_file="$1"
  shift
  {
    echo "[cmd] $*"
    "$@"
  } 2>&1 | tee -a "${log_file}"
  local status=${PIPESTATUS[0]}
  if [[ ${status} -ne 0 ]]; then
    echo "[error] 命令失败，退出码=${status}" | tee -a "${log_file}" >&2
    exit "${status}"
  fi
}

for exp_name in "${EXPERIMENTS[@]}"; do
  exp_out="${OUTPUT_ROOT}/${exp_name}"
  exp_log="${LOG_DIR}/${exp_name}_$(date +%Y%m%d_%H%M%S).log"
  final_iter="$(final_iter_for_exp "${exp_name}")"
  train_args="$(build_train_args "${exp_name}")"
  mkdir -p "${exp_out}"

  echo "[start] experiment=${exp_name} final_iter=${final_iter} time=$(date '+%F %T %Z')" | tee -a "${exp_log}"

  for scene in "${SCENES[@]}"; do
    scene_root="${LLFF_ROOT}/${scene}"
    model_path="${exp_out}/${scene}_n${N_SPARSE}_r${RESOLUTION}_eval"
    result_json="${model_path}/results.json"
    render_dir="${model_path}/test/ours_${final_iter}/renders"
    point_cloud="${model_path}/point_cloud/iteration_${final_iter}/point_cloud.ply"

    echo "[scene] ${scene} exp=${exp_name}" | tee -a "${exp_log}"

    if [[ ! -d "${scene_root}" ]]; then
      echo "[warn] 场景目录不存在，跳过: ${scene_root}" | tee -a "${exp_log}"
      continue
    fi

    if [[ -f "${result_json}" ]]; then
      echo "[skip] results.json 已存在: ${result_json}" | tee -a "${exp_log}"
      continue
    fi

    if [[ ! -f "${point_cloud}" ]]; then
      # shellcheck disable=SC2086
      run_step "${exp_log}" uv run python train.py \
        -s "${scene_root}" \
        -m "${model_path}" \
        --mvs_config "${MVS_CONFIG}" \
        --n_sparse "${N_SPARSE}" \
        -r "${RESOLUTION}" --eval \
        ${train_args}
    else
      echo "[resume] 已检测到训练输出，跳过 train: ${point_cloud}" | tee -a "${exp_log}"
    fi

    if [[ ! -d "${render_dir}" ]]; then
      run_step "${exp_log}" uv run python render.py \
        -s "${scene_root}" \
        -m "${model_path}" \
        --n_sparse "${N_SPARSE}" \
        --iteration "${final_iter}"
    else
      echo "[resume] 已检测到 render 输出，跳过 render: ${render_dir}" | tee -a "${exp_log}"
    fi

    run_step "${exp_log}" uv run python metrics.py -m "${model_path}"

    run_step "${exp_log}" uv run python scripts/generate_llff_tables.py \
      --output-root "${exp_out}" \
      --markdown "${exp_out}/LLFF_BENCHMARK.md"
  done

  run_step "${exp_log}" uv run python scripts/generate_llff_tables.py \
    --output-root "${exp_out}" \
    --markdown "${exp_out}/LLFF_BENCHMARK.md"

  echo "[done] experiment=${exp_name} final_iter=${final_iter} time=$(date '+%F %T %Z')" | tee -a "${exp_log}"
done
