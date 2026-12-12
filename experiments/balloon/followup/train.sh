#!/usr/bin/env bash
set -euo pipefail
: "${SADL_ROOT:?Set SADL_ROOT to the official zju3dv/SADL checkout at 45dc31a}"
mkdir -p outputs
extra=()
if [[ -n "${INTACT_ROOT:-}" ]]; then
  extra=(-v "$INTACT_ROOT:/intact:ro")
fi
exec docker run --rm --init --user "$(id -u):$(id -g)" --cpus 1 \
  -e PYTHONDONTWRITEBYTECODE=1 -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
  -e PYTHONPATH=/sadl/src/model:/work -v "$SADL_ROOT:/sadl:ro" "${extra[@]}" \
  -v "$PWD:/work:ro" -v "$PWD/outputs:/outputs" -w /work "${SADL_IMAGE:-crazyflow:dani-sadl}" \
  python experiments/balloon/followup/train.py "$@"
