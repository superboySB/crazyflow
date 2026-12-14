#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -n ${GPU_RUNNER:-} ]]; then
    runner=("$GPU_RUNNER" "${GPU:-0}")
else
    runner=(docker run --gpus "device=${GPU:-0}" --user "$(id -u):$(id -g)" -e HOME=/tmp)
fi
mkdir -p outputs
common=(--rm --init -v "$PWD:/work:ro" -v "$PWD/outputs:/work/outputs:rw" -w /work
        -e USER=yopo -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2 -e PYTHONDONTWRITEBYTECODE=1
        --entrypoint python)
case "${1:-}" in
    flight) shift
        exec "${runner[@]}" "${common[@]}" -e PYTHONPATH=/sim:/sim/upstream/YOPO \
            crazyflow:dani-yopo-native flight.py "$@" ;;
    train) shift
        exec "${runner[@]}" "${common[@]}" -e PYTHONPATH=/work/sim2sim/yopo/upstream/YOPO \
            -e CUBLAS_WORKSPACE_CONFIG=:4096:8 \
            "${TORCH_IMAGE:-cf-flight:torch}" -u train.py "$@" ;;
    *) echo "Usage: ./run.sh {flight|train} [--help]" >&2; exit 2 ;;
esac
