#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p outputs
module=experiments.gap.run
if [[ ${1:-} == dropout ]]; then
  shift
  module=experiments.gap.dropout
fi
exec docker run --rm --init --user "$(id -u):$(id -g)" --shm-size=2g --cpus="${GAP_CPUS:-4}" \
  -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e XLA_PYTHON_CLIENT_PREALLOCATE=false \
  -e XLA_CLIENT_MEM_FRACTION=0.14 -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
  -e JAX_COMPILATION_CACHE_DIR=/work/outputs/.cache/jax \
  -v "$PWD":/work:ro -v "$PWD/outputs":/work/outputs -w /work \
  --gpus "device=${GPU:-0}" -e JAX_PLATFORMS=cuda \
  "${GAP_IMAGE:-crazyflow:dani-zuanfeng}" python -m "$module" "$@"
