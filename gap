#!/usr/bin/env bash
# Usage: GPU=7 ./gap train ...  |  ./gap play ...  |  ./gap python -m ...
set -euo pipefail
cd "$(dirname "$0")"
image=${GAP_IMAGE:-crazyflow:dani-jepa}
device=${GPU:-cpu}
mkdir -p outputs/{cache,tmp}
options=(--rm --init --user "$(id -u):$(id -g)" --shm-size=2g -w /work
  -e HOME=/work/outputs -e TMPDIR=/work/outputs/tmp -e MPLCONFIGDIR=/work/outputs/cache/mpl -e PYTHONDONTWRITEBYTECODE=1 -e XLA_PYTHON_CLIENT_PREALLOCATE=false
  -e JAX_COMPILATION_CACHE_DIR=/outputs/.cache/jax
  -v "$PWD":/work:ro -v "$PWD/outputs":/work/outputs -v "$PWD/outputs":/outputs)
if [[ $device == cpu ]]; then
  options+=(-e JAX_PLATFORMS=cpu)
elif [[ $device =~ ^[0-9]+$ ]]; then
  options+=(--gpus "device=$device" -e JAX_PLATFORMS=cuda)
else
  echo "GPU must be cpu or a single device number" >&2
  exit 2
fi
case "${1:-}" in
  build|setup) exec docker build -f docker/crazyflow.Dockerfile -t "$image" . ;;
  tensorboard)
    shift
    port=${TB_PORT:-6006}
    [[ $port =~ ^[1-9][0-9]{0,4}$ && $port -le 65535 ]] || { echo 'Invalid TB_PORT' >&2; exit 2; }
    image=${TB_IMAGE:-$image}
    if [[ $# == 0 ]]; then
      set -- --logdir outputs
    fi
    options+=(-p "127.0.0.1:$port:6006")
    echo "TensorBoard http://127.0.0.1:$port"
    set -- tensorboard --host 0.0.0.0 --port 6006 --load_fast=false "$@" ;;
  play)
    shift
    if [[ " $* " != *" --headless "* && " $* " != *" --record "* && " $* " != *" --record="* && " $* " != *" --help "* ]]; then
      : "${DISPLAY:?X11 DISPLAY is required for interactive replay. Try --headless}"
      options+=(-e DISPLAY --hostname "$(hostname)" -e MUJOCO_GL=glfw -v /tmp/.X11-unix:/tmp/.X11-unix:ro)
      auth=${XAUTHORITY:-$HOME/.Xauthority}
      if [[ -f $auth ]]; then options+=(-v "$auth:/tmp/gap.auth:ro" -e XAUTHORITY=/tmp/gap.auth); fi
    fi
    set -- python -m zuanfeng.play "$@" ;;
  identify) shift; exec scripts/identify.sh "$@" ;;
  curriculum) shift; exec scripts/curriculum.sh "$@" ;;
  steep) shift; exec scripts/steep.sh "$@" ;;
  train|convert)
    module=$1
    shift
    if [[ " $* " != *" --init "* && " $* " != *" --init="* && " $* " != *" --help "* ]]; then
      if [[ $module == convert ]]; then scripts/initial.sh attitude; else scripts/initial.sh; fi
    fi
    set -- python -m "zuanfeng.$module" "$@" ;;
  evaluate) module=$1; shift; set -- python -m "zuanfeng.$module" "$@" ;;
  test) shift; set -- python -m pytest -p no:cacheprovider "$@" ;;
  ''|-h|--help) echo 'Usage: ./gap build|identify|steep|curriculum|convert|train|evaluate|play|test|tensorboard|python ...'; exit 0 ;;
esac
exec docker run "${options[@]}" "$image" "$@"
