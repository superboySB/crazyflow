#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
image=${YOPO_SIM_IMAGE:-crazyflow:dani-yopo-native}
case ${1:-} in
    build)
        shift
        exec docker build --network host --tag "$image" "$@" sim2sim/yopo
        ;;
    test|compare|play|camera) ;;
    *)
        echo "Usage: ./yopo sim2sim build [docker build options]"
        echo "       ./yopo sim2sim test"
        echo "       ./yopo sim2sim camera"
        echo "       ./yopo sim2sim {compare|play} --policy FILE [--seed 3] [--episodes 1] [--workers 1] [--maze-type 5] [--output outputs/yopo-sim2sim] [--gui]"
        exit 2
        ;;
esac
gpu=${YOPO_GPU:-0}
[[ $gpu =~ ^[0-9]+$ ]] || { echo "YOPO_GPU must be a single index" >&2; exit 2; }
mkdir -p outputs
opts=(--rm --init --user "$(id -u):$(id -g)" --gpus "device=$gpu"
      --env HOME=/tmp --env OPENBLAS_NUM_THREADS=1
      --volume "$PWD:/work:ro" --volume "$PWD/outputs:/work/outputs:rw")
if [[ $1 == test ]]; then
    exec docker run "${opts[@]}" --entrypoint xvfb-run "$image" -a python /sim/smoke.py
fi
if [[ $1 == camera ]]; then
    [[ $# == 1 ]] || { echo "Usage: ./yopo sim2sim camera" >&2; exit 2; }
    opts+=(-w /work --entrypoint python)
    docker run "${opts[@]}" -e PYTHONPATH=/sim:/sim/upstream/YOPO "$image" \
        sim2sim/yopo/camera.py native
    exec docker run "${opts[@]}" -e PYTHONPATH=/work -e JAX_PLATFORMS=cuda \
        "${YOPO_IMAGE:-crazyflow:dani-yopo}" sim2sim/yopo/camera.py jax
fi
for option in "$@"; do
    if [[ $option == --gui ]]; then
        opts+=(--env "DISPLAY=${DISPLAY:?Need local X11 for --gui}" --env QT_X11_NO_MITSHM=1
               --volume /tmp/.X11-unix:/tmp/.X11-unix:ro --hostname "$(hostname)")
        auth=${XAUTHORITY:-$HOME/.Xauthority}
        if [[ -r $auth ]]; then
            opts+=(--env XAUTHORITY=/tmp/Xauthority --volume "$auth:/tmp/Xauthority:ro")
        fi
    fi
done
exec docker run "${opts[@]}" "$image" "$@"
