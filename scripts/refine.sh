#!/usr/bin/env bash
# Fixed-budget follow-up. Train just the steepest expert, or insert a saved expert.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -lt 2 || $# -gt 3 || $2 != outputs/* || "/$2/" == */../* || -e $2 ]]; then
  echo 'Usage: scripts/refine.sh rate|attitude outputs/new-directory [trained-expert.npz]' >&2
  exit 2
fi
case $1 in
  rate) base=assets/policy.npz ;;
  attitude) base=assets/comparison.npz ;;
  *) echo 'Choose rate or attitude.' >&2; exit 2 ;;
esac
root=$2
for index in 0 1 2 3; do
  GPU=cpu ./gap python -m zuanfeng.bundle --extract "$base" --index "$index" --output "$root/$index.npz"
done
if [[ $# == 3 ]]; then
  expert=$3
else
  ./gap train --init "$root/3.npz" --stage speed4 --min-roll 60 --max-roll 71 \
    --batch 512 --steps 4200 --seed 1207 --lr .000025 --tracking .00005 --edge 0 \
    --lat 28 --vx 2.94 --vpen .075 --angle 11 --rates .004 --speed 2.15 --center 2100 \
    --delta .063 --clearance .23 --reserve .00145 --heading-penalty 1.8 --recovery .33 \
    --no-augment --output "$root/fit"
  expert=$root/fit/best.npz
fi
GPU=cpu ./gap python -m zuanfeng.bundle --thresholds 35 50 59 \
  --models "$root/0.npz" "$root/1.npz" "$root/2.npz" "$expert" --output "$root/policy.npz"
