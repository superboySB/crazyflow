#!/bin/bash
set -euo pipefail
root=${CF_CODE:-/work}
src=${CF_UPSTREAM:-$root/outputs/upstream}
export PYTHONPATH="$root:$src:${PYTHONPATH:-}"
export AVM_ROOT="$src"
export FFMPEG="$root/outputs/ffmpeg"
exec /isaac-sim/python.sh -m experiment.official "$@"
