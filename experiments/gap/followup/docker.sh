#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p outputs
target=run
if [[ ${1:-} == longer || ${1:-} == robust || ${1:-} == controls || ${1:-} == audit || ${1:-} == verify ]]; then target="$1"; shift; fi
exec docker run --rm --init --user "$(id -u):$(id -g)" --shm-size=2g --cpus=3 \
  -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e XLA_PYTHON_CLIENT_PREALLOCATE=false \
  -e XLA_CLIENT_MEM_FRACTION=0.19 -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
  -e JAX_COMPILATION_CACHE_DIR=/work/outputs/.cache/jax \
  -v "$PWD":/work:ro -v "$PWD/outputs":/work/outputs -w /work \
  --gpus "device=${GPU:-0}" -e JAX_PLATFORMS=cuda \
  "${GAP_IMAGE:-crazyflow:dani-zuanfeng}" python -u -m "experiments.gap.followup.$target" "$@"
