#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLFF_ROOT="/home/xy3/proj/cjf-bs/nerf_llff_data"
OUTPUT_ROOT="/home/xy3/proj/cjf-bs/output/virtual_conservative_leaves_probe"
SCENES=(leaves)
EXPERIMENTS=(baseline cons60d800 cons120d1000 cons120d1000_icinit cons120d1000_icinit_msrc)
RESOLUTION=8
N_SPARSE=3
MVS_CONFIG="./mvs_modules/configs/config_mvsformer.json"
FINAL_ITER=2000

usage() {
  cat <<'EOF'
用法:
  bash scripts/run_virtual_conservative_leaves_probe.sh [选项]

说明:
  只跑 leaves，用来测试“虚拟视角保守化 + 虚拟深度延迟启用”是否能救回最脆弱场景。

实验:
  baseline       原始师兄 baseline
  cons60d800     60 个虚拟视角, r_scale=1.25, 虚拟深度从 800 iter 开始并在 800 iter 内升满
  cons120d1000   120 个虚拟视角, r_scale=1.5, 虚拟深度从 1000 iter 开始并在 800 iter 内升满
  cons120d1000_icinit
                 在 cons120d1000 基础上，把初始化置信度传递到初始 opacity/scale
  cons120d1000_icinit_msrc
                 在 cons120d1000_icinit 基础上，改成多源一致虚拟深度并用一致性置信度加权

选项:
  --llff-root PATH        LLFF 数据根目录
  --output-root PATH      输出根目录
  --scenes "a b"          覆盖默认场景，默认 leaves
  --experiments "..."     选择实验子集: baseline cons60d800 cons120d1000 cons120d1000_icinit cons120d1000_icinit_msrc
  --resolution INT        默认 8
  --n-sparse INT          默认 3
  -h, --help              显示帮助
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

build_train_args() {
  local exp_name="$1"
  case "${exp_name}" in
    baseline)
      echo ""
      ;;
    cons60d800)
      echo "--virtual_view_count 60 --virtual_pose_r_scale 1.25 --virtual_depth_start_iter 800 --virtual_depth_warmup_iters 800"
      ;;
    cons120d1000)
      echo "--virtual_view_count 120 --virtual_pose_r_scale 1.5 --virtual_depth_start_iter 1000 --virtual_depth_warmup_iters 800"
      ;;
    cons120d1000_icinit)
      echo "--virtual_view_count 120 --virtual_pose_r_scale 1.5 --virtual_depth_start_iter 1000 --virtual_depth_warmup_iters 800 --init_conf_aware_primitives --init_conf_opacity_min 0.05 --init_conf_opacity_max 0.22 --init_conf_scale_mult_min 0.8 --init_conf_scale_mult_max 1.2"
      ;;
    cons120d1000_icinit_msrc)
      echo "--virtual_view_count 120 --virtual_pose_r_scale 1.5 --virtual_depth_start_iter 1000 --virtual_depth_warmup_iters 800 --init_conf_aware_primitives --init_conf_opacity_min 0.05 --init_conf_opacity_max 0.22 --init_conf_scale_mult_min 0.8 --init_conf_scale_mult_max 1.2 --virtual_multi_source_prior --virtual_consistency_min_views 2 --virtual_consistency_rel_tol 0.10"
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
  train_args="$(build_train_args "${exp_name}")"
  mkdir -p "${exp_out}"

  echo "[start] experiment=${exp_name} time=$(date '+%F %T %Z')" | tee -a "${exp_log}"

  for scene in "${SCENES[@]}"; do
    scene_root="${LLFF_ROOT}/${scene}"
    model_path="${exp_out}/${scene}_n${N_SPARSE}_r${RESOLUTION}_eval"
    result_json="${model_path}/results.json"
    render_dir="${model_path}/test/ours_${FINAL_ITER}/renders"
    point_cloud="${model_path}/point_cloud/iteration_${FINAL_ITER}/point_cloud.ply"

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
        --n_sparse "${N_SPARSE}"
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

  echo "[done] experiment=${exp_name} time=$(date '+%F %T %Z')" | tee -a "${exp_log}"
done
