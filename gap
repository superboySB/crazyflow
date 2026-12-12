#!/usr/bin/env bash
# Usage: GPU=7 ./gap train ...  |  ./gap play ...  |  ./gap python -m ...
set -euo pipefail
cd "$(dirname "$0")"
image=${GAP_IMAGE:-crazyflow:dani-zuanfeng}
device=${GPU:-cpu}
mkdir -p outputs
options=(--rm --init --user "$(id -u):$(id -g)" --shm-size=2g -w /work
  -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e XLA_PYTHON_CLIENT_PREALLOCATE=false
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
  identify) shift; exec scripts/identify.sh "$@" ;;
  tensorboard)
    shift
    port=${TB_PORT:-6006}
    [[ $port =~ ^[1-9][0-9]{0,4}$ && $port -le 65535 ]] || { echo 'Invalid TB_PORT' >&2; exit 2; }
    image=${TB_IMAGE:-$image}
    if [[ $# == 0 ]]; then
      if [[ -d outputs/tensorboard ]]; then
        set -- --logdir outputs/tensorboard
      else
        set -- --logdir docs/rgb2/tensorboard
      fi
    fi
    options+=(-p "127.0.0.1:$port:6006")
    echo "TensorBoard http://127.0.0.1:$port"
    set -- tensorboard --host 0.0.0.0 --port 6006 --load_fast=false "$@" ;;
  tb-export) shift; set -- python -m zuanfeng.tb "$@" ;;
  play)
    shift
    if [[ " $* " != *" --headless "* && " $* " != *" --record "* && " $* " != *" --record="* && " $* " != *" --help "* ]]; then
      : "${DISPLAY:?X11 DISPLAY is required for interactive replay. Try --headless}"
      options+=(-e DISPLAY --hostname "$(hostname)" -e MUJOCO_GL=glfw -v /tmp/.X11-unix:/tmp/.X11-unix:ro)
      auth=${XAUTHORITY:-$HOME/.Xauthority}
      if [[ -f $auth ]]; then options+=(-v "$auth:/tmp/gap.auth:ro" -e XAUTHORITY=/tmp/gap.auth); fi
    fi
    set -- python -m zuanfeng.play "$@" ;;
  train|evaluate|compare) module=$1; shift; set -- python -m "zuanfeng.$module" "$@" ;;
  test) shift; set -- python -m pytest -p no:cacheprovider "$@" ;;
  '') echo 'Usage: ./gap build|train|evaluate|compare|play|test|identify|tb-export|tensorboard|python ...'; exit 0 ;;
esac
exec docker run "${options[@]}" "$image" "$@"
