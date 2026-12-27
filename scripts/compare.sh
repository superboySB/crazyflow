#!/usr/bin/env bash
# Each seed is run once per method. All files go to outputs/runs.
set -euo pipefail
cd "$(dirname "$0")"/..
export CF_BANDWIDTH=1.0
weights=${CF_GAIN:-/work/release/selected.npz}
run_block() {
  local spec=$1 wind=$2 vision=$3 n=$4 seed=$5 strategies=proposed_rpi,proposed
  local factor=1.0 model=$weights
  case $spec in
    base) model=original
      if [[ $wind == 0.6 ]];then strategies=gnss,baseline,funnel,$strategies;fi ;;
    const) model=constant ;;
    control) model=control; factor=2.25 ;;
    fixedfast) model=constant; factor=2.25 ;;
    high) factor=2.25 ;;
  esac
  CF_BANDWIDTH=$factor CF_GAIN=$model ./dani benchmark --strategies "$strategies" --vision "$vision" --n "$n" \
    --env industrial --wind "$wind" --seed0 "$seed" --out "$spec-$wind-$vision.json"
}
for factor in 1.0 1.6 2.25;do
  CF_BANDWIDTH=$factor CF_GAIN=$weights ./dani benchmark --strategies proposed_rpi,proposed --vision synthetic \
    --n 12 --env industrial --wind 1.0 --seed0 300 --out "tune-$factor.json"
done
for wind in 0.6 1.2; do
  for spec in base const learned control fixedfast high; do
    run_block "$spec" "$wind" synthetic 24 100
  done
done
for spec in base const learned control fixedfast high; do
  run_block "$spec" 1.0 render 8 220
done
CF_DEVICE=cpu ./dani python -m experiment.landing
