#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLFF_ROOT="/home/xy3/proj/cjf-bs/nerf_llff_data"
OUTPUT_ROOT="/home/xy3/proj/cjf-bs/output/best_msrc_grid"
SCENES=(fern flower fortress horns leaves orchids room trex)
N_SPARSE_LIST=(3 6 9)
RESOLUTION_LIST=(4 8)
MVS_CONFIG="./mvs_modules/configs/config_mvsformer.json"
FINAL_ITER=2000

usage() {
  cat <<'EOF'
用法:
  bash scripts/run_best_msrc_grid_suite.sh [选项]

说明:
  使用当前最好配置 `cons120d1000_icinit_msrc`，
  对 LLFF 8 个场景执行 `n_sparse=3/6/9` 与 `resolution=4/8` 的组合测试。

选项:
  --llff-root PATH          LLFF 数据根目录
  --output-root PATH        输出目录
  --scenes "a b c"          指定场景子集
  --n-sparse-list "3 6 9"   指定输入视角数列表
  --resolutions "4 8"       指定分辨率列表
  -h, --help                显示帮助

示例:
  bash scripts/run_best_msrc_grid_suite.sh
  bash scripts/run_best_msrc_grid_suite.sh --scenes "fern leaves trex"
  bash scripts/run_best_msrc_grid_suite.sh --n-sparse-list "3 6" --resolutions "8"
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
    --n-sparse-list)
      read -r -a N_SPARSE_LIST <<< "$2"
      shift 2
      ;;
    --resolutions)
      read -r -a RESOLUTION_LIST <<< "$2"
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
echo "[info] N_SPARSE_LIST=${N_SPARSE_LIST[*]}"
echo "[info] RESOLUTION_LIST=${RESOLUTION_LIST[*]}"

bash scripts/install_extensions.sh

build_train_args() {
  echo "--virtual_view_count 120 --virtual_pose_r_scale 1.5 --virtual_depth_start_iter 1000 --virtual_depth_warmup_iters 800 --init_conf_aware_primitives --init_conf_opacity_min 0.05 --init_conf_opacity_max 0.22 --init_conf_scale_mult_min 0.8 --init_conf_scale_mult_max 1.2 --virtual_multi_source_prior --virtual_consistency_min_views 2 --virtual_consistency_rel_tol 0.10"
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

RUN_LOG="${LOG_DIR}/grid_$(date +%Y%m%d_%H%M%S).log"
TRAIN_ARGS="$(build_train_args)"

echo "[start] time=$(date '+%F %T %Z')" | tee -a "${RUN_LOG}"

for scene in "${SCENES[@]}"; do
  scene_root="${LLFF_ROOT}/${scene}"
  if [[ ! -d "${scene_root}" ]]; then
    echo "[warn] 场景目录不存在，跳过: ${scene_root}" | tee -a "${RUN_LOG}"
    continue
  fi

  for n_sparse in "${N_SPARSE_LIST[@]}"; do
    for resolution in "${RESOLUTION_LIST[@]}"; do
      model_path="${OUTPUT_ROOT}/${scene}_n${n_sparse}_r${resolution}_eval"
      result_json="${model_path}/results.json"
      render_dir="${model_path}/test/ours_${FINAL_ITER}/renders"
      point_cloud="${model_path}/point_cloud/iteration_${FINAL_ITER}/point_cloud.ply"

      echo "[scene] ${scene} n=${n_sparse} r=${resolution}" | tee -a "${RUN_LOG}"

      if [[ -f "${result_json}" ]]; then
        echo "[skip] results.json 已存在: ${result_json}" | tee -a "${RUN_LOG}"
        continue
      fi

      if [[ ! -f "${point_cloud}" ]]; then
        # shellcheck disable=SC2086
        run_step "${RUN_LOG}" uv run python train.py \
          -s "${scene_root}" \
          -m "${model_path}" \
          --mvs_config "${MVS_CONFIG}" \
          --n_sparse "${n_sparse}" \
          -r "${resolution}" --eval \
          ${TRAIN_ARGS}
      else
        echo "[resume] 已检测到训练输出，跳过 train: ${point_cloud}" | tee -a "${RUN_LOG}"
      fi

      if [[ ! -d "${render_dir}" ]]; then
        run_step "${RUN_LOG}" uv run python render.py \
          -s "${scene_root}" \
          -m "${model_path}" \
          --n_sparse "${n_sparse}"
      else
        echo "[resume] 已检测到 render 输出，跳过 render: ${render_dir}" | tee -a "${RUN_LOG}"
      fi

      run_step "${RUN_LOG}" uv run python metrics.py -m "${model_path}"

      run_step "${RUN_LOG}" uv run python scripts/generate_llff_tables.py \
        --output-root "${OUTPUT_ROOT}" \
        --markdown "${OUTPUT_ROOT}/LLFF_BENCHMARK.md"
    done
  done
done

run_step "${RUN_LOG}" uv run python scripts/generate_llff_tables.py \
  --output-root "${OUTPUT_ROOT}" \
  --markdown "${OUTPUT_ROOT}/LLFF_BENCHMARK.md"

echo "[done] time=$(date '+%F %T %Z')" | tee -a "${RUN_LOG}"
