#!/usr/bin/env bash
# Run from the extracted dani root with the observation patch already applied.
set -euo pipefail
here=experiments/balloon/followup
mode=${1:-all}
if [[ "$mode" != all && "$mode" != replay ]]; then
  echo "Usage: $0 [all|replay]" >&2
  exit 2
fi
base="/outputs/balloon-$mode"
host="outputs/balloon-$mode"
if [[ -e "$host" ]]; then
  echo "Refusing to overwrite $host" >&2
  exit 2
fi
mkdir -p "$host"
training="$here/results"
if [[ "$mode" == all ]]; then
  : "${SADL_ROOT:?Set SADL_ROOT to your SADL checkout}"
  : "${INTACT_ROOT:?Set INTACT_ROOT to your INTACT-JEPA checkout}"
  training="$base"
  experiments/balloon/run.sh "$here/collect.py" --output "$base/author-data"
fi
run_seed() {
  local group="$1" seed="$2"
  shift 2
  local -a extra=()
  if ((seed>=85)); then extra+=(--probe-seeds 8422 8423 --eval-seeds 8432 8433); fi
  if [[ "$group:$seed" == author:81 || "$group:$seed" == repeat:85 ]]; then extra+=(--include-teacher); fi
  if [[ "$mode" == all ]]; then
    "$here/train.sh" --data "$base/author-data" --output "$base/$group-train" --seeds "$seed" --arms "$@"
  fi
  BALLOON_CPUS=1 experiments/balloon/run.sh "$here/closed_loop.py" --policies "$training/$group-train/policies" \
    --seed "$seed" --output "$base/$group-eval/$seed" "${extra[@]}" --arms "$@"
}
for group in author intent repeat combined dual; do
  case "$group" in
    author) start=81; arms=(bc wm sadl);;
    intent) start=81; arms=(intact intact_sadl);;
    repeat) start=85; arms=(bc sadl);;
    combined) start=85; arms=(intact_sadl);;
    dual) start=85; arms=(intact);;
  esac
  pids=()
  for ((seed=start;seed<start+4;seed++)); do
    run_seed "$group" "$seed" "${arms[@]}" > "$host/$group-$seed.log" 2>&1 &
    pids+=("$!")
  done
  failed=0
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  if ((failed)); then echo "See $host/$group-*.log" >&2; exit 1; fi
done
experiments/balloon/run.sh "$here/audit.py" --root "$base" --training "$training" > "$host/aggregate.json"
echo "$host/aggregate.json"
