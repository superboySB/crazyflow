#!/usr/bin/env bash
# Native RGB evaluation. Keep batch and seed fixed for paired comparisons.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -lt 2 || $# -gt 4 || $2 != outputs/* || "/$2/" == */../* || -e $2 ]]; then
  echo 'Usage: scripts/angles.sh checkpoint.npz outputs/new-dir [seed [episodes-per-band]]' >&2
  exit 2
fi
for low in 0 20 30 40; do
  high=$((low + 10))
  n=${4:-512}
  if [[ $low == 0 ]]; then
    high=30
    n=${4:-1024}
  fi
  ./gap evaluate --camera mujoco --checkpoint "$1" --batch 32 --seed "${3:-1256327}" \
    --min-roll "$low" --max-roll "$high" --episodes "$n" --output "$2/$low"
done
