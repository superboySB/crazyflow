#!/usr/bin/env bash
set -euo pipefail
mkdir -p outputs
exec docker run --rm --init --user "$(id -u):$(id -g)" --cpus "${BALLOON_CPUS:-4}" --gpus "device=${BALLOON_GPU:-0}" \
  -e JAX_PLATFORMS=cuda -e XLA_PYTHON_CLIENT_PREALLOCATE=false -e "XLA_PYTHON_CLIENT_MEM_FRACTION=${BALLOON_FRACTION:-0.12}" \
  -e OPENBLAS_NUM_THREADS=1 -e JAX_COMPILATION_CACHE_DIR=/outputs/.jax -e PYTHONPATH=/work \
  -v "$PWD:/work:ro" -v "$PWD/outputs:/outputs" -w /work "${BALLOON_IMAGE:-crazyflow:dani}" python "$@"
