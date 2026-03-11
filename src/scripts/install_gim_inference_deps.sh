#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

uv pip install \
  einops==0.3.0 \
  kornia==0.6.10 \
  yacs==0.1.8 \
  loguru==0.5.3 \
  imagesize==1.2.0 \
  joblib==1.0.1 \
  omegaconf \
  h5py==3.10.0 \
  pillow \
  matplotlib
