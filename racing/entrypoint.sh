#!/usr/bin/env bash
set -euo pipefail
export PATH="/opt/racing-jax/bin:${PATH}"
export PYTHONPATH="/workspace/crazyflow${PYTHONPATH:+:${PYTHONPATH}}"
export SCIPY_ARRAY_API=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export MPLBACKEND="${MPLBACKEND:-Agg}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
RACING_CUDA_LIBS=""
for RACING_CUDA_LIB in /opt/racing-jax/lib/python3.12/site-packages/nvidia/*/lib; do
    if [[ -d "$RACING_CUDA_LIB" ]]; then
        RACING_CUDA_LIBS="${RACING_CUDA_LIBS:+${RACING_CUDA_LIBS}:}${RACING_CUDA_LIB}"
    fi
done
export LD_LIBRARY_PATH="${RACING_CUDA_LIBS}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
unset RACING_CUDA_LIB RACING_CUDA_LIBS
exec "$@"
