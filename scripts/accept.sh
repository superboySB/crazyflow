#!/usr/bin/env bash
# Full fixed-checkpoint protocol. The native renderer is CPU-only, including the NumPy replay.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# != 1 || $1 != outputs/* || "/$1/" == */../* || -e $1 ]]; then
  echo 'Usage: [GPU=0] [EVAL_JOBS=1] scripts/accept.sh outputs/new-directory' >&2
  exit 2
fi
root=$1
jobs=${EVAL_JOBS:-1}
if [[ ! $jobs =~ ^([1-9]|1[0-9]|2[0-9]|30)$ ]]; then
  echo 'Choose 1 to 30 CPU workers. Each parallel worker uses 8 logical CPUs.' >&2
  exit 2
fi
if ((jobs > 1 && jobs * 8 > $(nproc))); then
  echo 'Too many workers for the available CPUs.' >&2
  exit 2
fi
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
  GPU=cpu ./gap "${command[@]}" python -m zuanfeng.evaluate --camera mujoco --checkpoint "assets/$model.npz" \
    --episodes "$n" --seed 9187301 --batch 32 --min-roll "${band%-*}" --max-roll "${band#*-}" \
    --output "$root/$label" "$@" >"$root/$label.log" 2>&1 &
  pids[slot]=$!
  slot=$(((slot + 1) % jobs))
}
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
  ./gap evaluate --checkpoint "assets/$model.npz" --camera jax --episodes 16384 --batch 512 \
    --seed 9187301 --max-roll 60 --output "$root/$model-fast" >"$root/$model-fast.log" 2>&1 || failed=1
done
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
if ((failed)); then
  echo "Evaluation failed. See $root/*.log" >&2
  exit 1
fi
grep -H '"success"' "$root"/*.log
