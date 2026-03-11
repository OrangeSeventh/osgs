#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLFF_ROOT="${1:-/home/xy3/proj/cjf-bs/nerf_llff_data}"
OUTPUT_ROOT="${2:-/home/xy3/proj/cjf-bs/output/llff_batch}"
LOG_DIR="${OUTPUT_ROOT}/logs"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="${LOG_DIR}/llff_batch_${TIMESTAMP}.log"

mkdir -p "${LOG_DIR}"

cd "${ROOT_DIR}"

echo "[info] LLFF root: ${LLFF_ROOT}"
echo "[info] Output root: ${OUTPUT_ROOT}"
echo "[info] Log file: ${LOG_FILE}"

set +e
{
  echo "[start] $(date '+%F %T %Z')"
  bash scripts/llff_batch.sh "$@"
  status=$?
  echo "[end] $(date '+%F %T %Z') exit=${status}"
  exit "${status}"
} 2>&1 | tee -a "${LOG_FILE}"
status=${PIPESTATUS[0]}
set -e

exit "${status}"
