#!/usr/bin/env bash
# All paths are relative to the mounted project. No downloads after image setup.
set -euo pipefail
cd "$(dirname "$0")/.."
root=${1:-outputs/retrain}
case "$root" in
  outputs/?*) ;;
  *) echo "Usage: scripts/reproduce.sh outputs/new-directory" >&2; exit 2 ;;
esac
mkdir -p "$root"
if [[ -n $(ls -A "$root") ]]; then
    echo "Select an empty output directory to protect earlier runs." >&2
    exit 2
fi
if [[ ${SOLVE:-0} == 1 || -n ${CINE_PARAMS:-} ]]; then
    GPU=cpu ./cine python -m cinema.loops --out "$root/loops.npz"
else
    cp assets/models/loops.npz "$root/loops.npz"
fi
train_base() {
    local name=$1
    shift
    ./cine python -m cinema.train --loops "$root/loops.npz" --batch 2048 --steps 4200 \
        --lr .0025 --out "$root/$name" "$@"
}
train_base base61
train_base jepa61 --aux 1
train_base hard61 --scale 1.65 --horizon 96
train_base hard62 --scale 1.65 --horizon 96 --seed 62
train_camera() {
    local name=$1
    shift
    ./cine python -m cinema.tracking --init "$root/hard61/actor.npz" --out "$root/$name" "$@"
}
train_camera track32
train_camera track37 --camera
train_camera frame37 --camera --framing 4
train_camera fast37 --camera --framing .45 --lr .0011
hard=(--difficult --horizon 100 --seed 84)
train_camera rush32 "${hard[@]}" --framing 4
train_camera rush37 "${hard[@]}" --camera --framing 4
train_camera rushcam "${hard[@]}" --camera --framing 2
train_camera rushfocus "${hard[@]}" --camera --framing 6
for style in orbit approach powerloop corkscrew; do
    opts=(--style "$style" --steps 2200 --loops "$root/loops.npz" --tracker "$root/base61/actor.npz")
    ./cine python -m cinema.amp "${opts[@]}" --out "$root/amp-$style"
    ./cine python -m cinema.amp "${opts[@]}" --out "$root/shot-$style" --shot-only
done
GPU=cpu ./cine python -m cinema.select --models "$root" --out "$root/development.csv"
GPU=cpu ./cine python -m cinema.benchmark --models "$root" --out "$root/results"
./cine python -m cinema.figures --results "$root/results/episodes.csv" --out "$root/results"
