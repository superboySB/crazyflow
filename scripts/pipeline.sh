#!/usr/bin/env bash
# Run from a new output directory. All training and evaluation run in Docker.
set -euo pipefail
cd "$(dirname "$0")/.."
root=${1:-outputs/reproduce}
[[ $root == outputs/* && $root != *..* && ! -e $root ]] || {
  echo 'Choose an unused directory under outputs/.' >&2
  exit 2
}
export GPU=${GPU:-0}
actors="$root/policies"
mkdir -p "$actors"
scripts/state.sh "$root/state" 42 43 44
for method in ppo bptt supermimic supertrack; do
  for seed in 42 43 44; do
    name=$method
    if [[ $seed != 42 ]]; then name=$method-$seed; fi
    cp "$root/state/$method-$seed/last.npz" "$actors/$name.npz"
  done
done
stage() {
  local name=$1 export_step=$2
  shift 2
  ./gap train --output "$root/$name" "$@"
  cp "$root/$name/$export_step.npz" "$actors/$name.npz"
}
stage robust last --method bptt --init "$actors/bptt.npz" --steps 1536 --interval 128 \
  --batch 1536 --domain 1.6 --focus 1 --lr .0007
stage refine last --method bptt --init "$actors/robust.npz" --steps 1024 --interval 128 \
  --batch 1024 --domain 1.6 --focus 1 --lr .0003 --clearance .25
stage rgb-ppo last --method ppo --obs rgb --batch 768 --lr .0003 --steps 1536 --interval 128
stage student last --method bptt --obs rgb --batch 384 --steps 1280 --interval 128 \
  --focus .55 --teacher "$actors/robust.npz" --distill .08 --augment
stage direct last --method bptt --obs rgb --batch 512 --steps 2800 --interval 200 --lr .0015
stage focus last --method bptt --obs rgb --init "$actors/direct.npz" --steps 1800 --batch 512 \
  --interval 120 --lr .00035 --focus .65
stage aug best --method bptt --obs rgb --augment --init "$actors/focus.npz" --steps 1800 \
  --batch 384 --interval 120 --lr .00025 --focus .75
stage rgb best --method bptt --obs rgb --augment --init "$actors/aug.npz" --steps 1600 \
  --batch 384 --interval 100 --lr .00022 --domain 1.2 --focus .75 --clearance .055
./gap compare --episodes 8192 --seed 714203 --output "$root/test" pd observer "$actors"/*.npz
GPU=cpu ./gap python -m zuanfeng.camera_check --checkpoint "$actors/rgb.npz" \
  --episodes 256 --seed 77431 --output "$root/camera.json"
