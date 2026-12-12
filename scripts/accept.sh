#!/usr/bin/env bash
# Fixed checkpoints or a pair of freshly trained bundles. MuJoCo uses the CPU in both cases.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -lt 1 || $# -gt 2 || $1 != outputs/* || "/$1/" == */../* || -e $1 ]]; then
  echo 'Usage: [GPU=0] [EVAL_JOBS=1] scripts/accept.sh outputs/new-directory [full|repeat]' >&2
  exit 2
fi
root=$1
profile=${2:-full}
case $profile in
  full|repeat) ;;
  *) echo 'Expected full or repeat' >&2; exit 2 ;;
esac
declare -A weights=(
  [policy]=${RATE_CHECKPOINT:-assets/policy.npz}
  [comparison]=${ATTITUDE_CHECKPOINT:-assets/comparison.npz}
)
jobs=${EVAL_JOBS:-1}
if [[ ! $jobs =~ ^([1-9]|1[0-9]|2[0-9]|3[0-2])$ ]]; then
  echo 'Choose 1 to 32 CPU workers. Each parallel worker uses 8 logical CPUs.' >&2
  exit 2
fi
if ((jobs > 1 && jobs * 8 > $(nproc))); then
  echo 'Too many workers for the available CPUs.' >&2
  exit 2
fi
# Catch swapped weights before starting a long CPU run.
GPU=cpu ./gap python -c '
import sys
from zuanfeng.deploy import RGBPolicy
for path, rate in zip(sys.argv[1:], (True, False), strict=True):
    actor = RGBPolicy(path)
    if actor.rate != rate:
        raise SystemExit(f"Incorrect control type for {path}: {actor.control}")
    print(actor.control, path)
' "${weights[policy]}" "${weights[comparison]}"
mkdir -p "$root"
declare -a pids
slot=0
failed=0
native() {
  local label=$1 model=$2 n=$3 band=$4
  shift 4
  local -a command=(env LP_NUM_THREADS=2)
  if [[ -n ${pids[$slot]:-} ]]; then
    wait "${pids[$slot]}" || failed=1
  fi
  if ((jobs > 1)); then command+=(taskset -c "$((slot * 8))-$((slot * 8 + 7))"); fi
  GPU=cpu ./gap "${command[@]}" python -m zuanfeng.evaluate --camera mujoco --checkpoint "${weights[$model]}" \
    --episodes "$n" --seed "$seed" --batch 32 --min-roll "${band%-*}" --max-roll "${band#*-}" \
    --output "$root/$label" "$@" >"$root/$label.log" 2>&1 &
  pids[slot]=$!
  slot=$(((slot + 1) % jobs))
}
if [[ $profile == repeat ]]; then
  for seed in 30117 30119 30121 30123; do
    mkdir -p "$root/$seed"
    for band in 0-60 0-65 60-65 65-70; do
      for model in policy comparison; do
        native "$seed/$model-$band" "$model" 1024 "$band"
      done
    done
  done
else
  seed=9187301
  for model in policy comparison; do
    for band in 0-30 0-50 0-60 0-65 0-70 30-40 40-50 50-60 60-65 65-70; do
      native "$model-$band" "$model" 1024 "$band"
    done
  done
  for model in policy comparison; do
    native "$model-numpy" "$model" 1024 0-60 --actor numpy
    native "$model-blind" "$model" 512 0-60 --blind
    native "$model-limit" "$model" 512 0-60 --height .05
    native "$model-gust" "$model" 512 0-60 --domain 1.5
    native "$model-yaw" "$model" 512 0-60 --heading-jitter 5
    ./gap evaluate --checkpoint "${weights[$model]}" --camera jax --episodes 16384 --batch 512 \
      --seed "$seed" --max-roll 60 --output "$root/$model-fast" >"$root/$model-fast.log" 2>&1 || failed=1
  done
fi
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
if ((failed)); then
  echo "Evaluation failed. See logs under $root" >&2
  exit 1
fi
if [[ $profile == repeat ]]; then
  GPU=cpu ./gap python -m zuanfeng.paired "$root"
else
  grep -H '"success"' "$root"/*.log
fi
