#!/usr/bin/env bash
# Everything after this entry point executes in Docker; no host Python installs.
set -euo pipefail
RACING_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$RACING_ROOT"
RACING_IMAGE="${RACING_IMAGE:-crazyflow:racing-jax}"
if [[ "${1:-}" == build ]]; then
    shift
    exec docker build -f racing/Dockerfile -t "$RACING_IMAGE" "$@" .
fi
if [[ $# == 0 || "${1:-}" == help ]]; then
    cat <<'HELP'
Usage (all Python and package installation stay inside Docker):
  racing/run.sh build
  racing/run.sh python -m racing.train --help
  RACING_GPU=none racing/run.sh python -m pytest racing -q
RACING_IMAGE selects an existing compatible image; RACING_CPU_SET defaults to 0-7.
Use RACING_GPU=none for CPU-only checks. No training starts without a command.
HELP
    exit 0
fi
RACING_OPTIONS=(--rm --user "$(id -u):$(id -g)" --shm-size=2g --label crazyflow.racing=true)
if [[ "${RACING_GPU:-all}" != none ]]; then
    RACING_OPTIONS+=(--gpus "${RACING_GPU:-all}")
else
    RACING_OPTIONS+=(-e JAX_PLATFORMS=cpu)
fi
if [[ -n "${RACING_CPU_SET:-0-7}" ]]; then RACING_OPTIONS+=(--cpuset-cpus="${RACING_CPU_SET:-0-7}"); fi
if [[ -n "${RACING_CONTAINER_NAME:-}" ]]; then RACING_OPTIONS+=(--name "$RACING_CONTAINER_NAME"); fi
mkdir -p outputs/racing/cache
exec docker run "${RACING_OPTIONS[@]}" --entrypoint /usr/local/bin/racing-entrypoint \
    -e HOME=/tmp -e USER=racing -e LOGNAME=racing -e SCIPY_ARRAY_API=1 \
    -e XLA_PYTHON_CLIENT_PREALLOCATE=false -e PYTHONDONTWRITEBYTECODE=1 \
    -e JAX_ENABLE_COMPILATION_CACHE=false \
    -e OMP_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8 -e MKL_NUM_THREADS=8 \
    -e PYTHONHASHSEED=0 -e RACING_IMAGE="$RACING_IMAGE" \
    -e JAX_COMPILATION_CACHE_DIR=/workspace/crazyflow/outputs/racing/cache \
    -e XDG_CACHE_HOME=/workspace/crazyflow/outputs/racing/cache/xdg \
    -e CUDA_CACHE_PATH=/workspace/crazyflow/outputs/racing/cache/cuda \
    -e PYTHONPATH=/workspace/crazyflow \
    -v "$RACING_ROOT:/workspace/crazyflow" -w /workspace/crazyflow \
    "$RACING_IMAGE" "$@"
