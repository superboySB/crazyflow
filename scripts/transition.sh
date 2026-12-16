#!/usr/bin/env bash
# Shared experiment names for the PyTorch and simulation containers.
set -euo pipefail
cd "$(dirname "$0")/.."
nav=${NAV_ROOT:-/nav}
data=$nav/data
src=$nav/refs/ScaleNav
full=$nav/runs/full
old=$nav/runs/waypoint
out=${TRANSITION_OUT:-$nav/runs/vla}
export PYTHONPATH="$PWD:$src/src:$nav/refs/open_solved_jepa/src:$nav/refs/SADL/src/model:${PYTHONPATH:-}"
stage=${1:-help}
trial=${2:-transition}
port=${PORT:-19740}

case "$stage" in
  cache)
    exec python scripts/cache_vla_text.py --source "$src" --wan "$nav/models/Wan2.2-TI2V-5B" --output "$out/text" ;;
  tof)
    exec python scripts/train_tof_foundation.py --previous "$old/tof/best.pt" --output "$out/tof" ;;
  summary)
    exec python scripts/summarize_transition.py --source "$src" --full "$full" --waypoint "$old" --root "$out" --output "${REPORTS:-reports}" ;;
  train|probe|serve|eval|merge) ;;
  *)
    echo "Usage: bash scripts/transition.sh {cache|tof|summary} or {train|probe|serve|eval|merge} TRIAL [SEED or SHARD]"
    echo "Trials: transition control residual original legacy tracked matched combined"
    [[ $stage == help ]] && exit 0
    exit 2 ;;
esac

upper=$out/transition
tof=$out/tof/best.pt
options=(--text "$out/text" --foundation)
loss=()
case "$trial" in
  legacy) upper=$old; options=(--foundation) ;;
  original) tof=$old/tof/best.pt; options=(--text "$out/text") ;;
  control|matched) upper=$out/control; loss=(--supervised-only) ;;
  residual|combined) upper=$out/residual; loss=(--residual) ;;
  transition|tracked) ;;
  *) echo "Unknown trial $trial" >&2; exit 2 ;;
esac
case "$trial" in
  tracked|matched|combined) options+=(--carry-waypoint) ;;
esac
binding=(--checkpoints "$upper" --tof-checkpoint "$tof")
run=$out/$trial/eval
sim=(--source "$src" --data "$data/interior" --output "$run" --shards 8)
case "$stage" in
  train)
    [[ $trial == transition || $trial == control || $trial == residual ]] || exit 2
    seeds=(0 1 2)
    if [[ -n ${3:-} ]]; then seeds=("$3"); fi
    exec python scripts/train_transition.py --source "$src" --root "$data/full" --pretrained "$full" \
      --output "$upper" --text "$out/text" --seeds "${seeds[@]}" "${loss[@]}" ;;
  probe)
    [[ $trial == transition || $trial == residual ]] || exit 2
    exec python scripts/probe_transition.py --root "$data/full" --source "$src" --checkpoints "$upper" \
      --text "$out/text" --output "$upper/probe.json" ;;
  serve)
    exec python scripts/serve_waypoint.py --models "$nav/models" --root "$data/full" "${binding[@]}" \
      --port "$port" --cuda-graph --modes net "${options[@]}" ;;
  eval)
    policies=()
    for s in 0 1 2; do policies+=(--policy "wp-net-$s=http://127.0.0.1:$((port+s))"); done
    shards=(0 1 2 3 4 5 6 7)
    if [[ -n ${3:-} ]]; then shards=("$3"); fi
    for i in "${shards[@]}"; do
      python scripts/evaluate_waypoint.py "${sim[@]}" "${binding[@]}" --shard "$i" --videos 2 \
        --mode dynamics --max-steps 100 --stop-confirmations 2 --stop-threshold 0.5 "${policies[@]}"
    done ;;
  merge)
    python scripts/evaluate_waypoint.py "${sim[@]}" "${binding[@]}" --merge
    exec python scripts/image_goal_reach.py --source "$src" --data "$data/interior" \
      --results "$run/episode_results.jsonl" --output "$run" ;;
esac
