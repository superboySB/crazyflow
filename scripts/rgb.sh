#!/usr/bin/env bash
# Reproduce the selected RGB lineage, or train all of the visual ablations.
set -euo pipefail
cd "$(dirname "$0")/.."
root=${1:-outputs/reproduce-rgb}
mode=${2:-winner}
if [[ $root != outputs/* || $root == *..* || -e $root || ! $mode =~ ^(winner|all|smoke)$ ]]; then
  echo 'Usage: scripts/rgb.sh outputs/NEW_DIRECTORY [winner|all|smoke]' >&2
  exit 2
fi
export GPU=${GPU:-0}
mkdir -p "$root/policies"
base=${BASE_POLICIES:-assets/policies}
selected=robustgru
extra=()
if [[ $mode == smoke ]]; then
  extra=(--batch 16 --val-batch 16 --steps 1 --interval 1)
fi

train_visual() {
  local name=$1 module=$2 selection=$3
  shift 3
  ./gap python -m "zuanfeng.$module" --output "$root/$name" "$@" "${extra[@]}"
  cp "$root/$name/$selection.npz" "$root/policies/$name.npz"
}

train_visual dagger dagger best --teacher "$base/refine.npz" --steps 1024
train_visual recurrent rgb_train best --init "$root/dagger/best.npz" --stabilize \
  --steps 1600 --lr .00018 --tracking .65 --clearance .10 --domain 1.55 --seed 61
train_visual robustgru rgb_train best --init "$root/recurrent/best.npz" --stabilize \
  --steps 2600 --lr .000095 --tracking .50 --clearance .23 --domain 1.74 --seed 63
if [[ $mode == all ]]; then
  train_visual precise rgb_train best --init "$root/robustgru/best.npz" --stabilize \
    --steps 2500 --lr .000068 --tracking .4 --clearance .27 --domain 1.69 --seed 65 \
    --pixel-jitter .055

  train_visual transfer rgb_train last --init "$root/robustgru/best.npz" --stabilize \
    --steps 2350 --lr .000055 --tracking .45 --clearance .25 --domain 1.70 --seed 66 \
    --pixel-jitter .105 --solid .25 --detach-solid

  train_visual mixed rgb_train last --init "$root/robustgru/best.npz" --stabilize \
    --steps 1900 --lr .000034 --tracking .4 --clearance .23 --domain 1.68 --seed 67 \
    --pixel-jitter .085 --solid .0625

  train_visual solid rgb_train last --init "$root/recurrent/best.npz" --stabilize \
    --steps 2250 --lr .000085 --tracking .5 --clearance .22 --domain 1.68 --seed 64 --solid .5
  train_visual wide rgb_train best --init "$base/rgb.npz" --frames 5
  train_visual long rgb_train best --init "$base/rgb.npz" --frames 10
  train_visual balanced rgb_train best --init "$base/rgb.npz" --frames 10 --stabilize \
    --steps 1400 --lr .00012 --tracking .65 --clearance .10 --domain 1.55
  train_visual controlled rgb_train best --init "$base/rgb.npz" --frames 6 --stabilize \
    --steps 1600 --lr .00012 --tracking .9 --clearance .18 --domain 1.55
  train_visual hardened rgb_train best --init "$root/controlled/best.npz" --stabilize \
    --steps 2500 --lr .000075 --tracking .85 --clearance .32 --domain 1.72 --seed 62
fi
winner="$root/policies/$selected.npz"
if [[ $mode == smoke ]]; then
  ./gap evaluate --checkpoint "$winner" --batch 16 --episodes 16
  exit
fi
./gap compare --episodes 8192 --batch 512 --seed 714203 --output "$root/test" \
  "$base/rgb.npz" "$root"/policies/*.npz
./gap compare --episodes 8192 --batch 512 --seed 851027 --output "$root/fresh" \
  "$base/rgb.npz" "$winner"
GPU=cpu ./gap python -m zuanfeng.camera_check --checkpoint "$base/rgb.npz" "$winner" \
  --seeds 77431 81137 94207 94651 --episodes 256 --suite --output "$root/camera.json"
