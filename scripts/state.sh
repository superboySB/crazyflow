#!/usr/bin/env bash
# Train the four state policies on the same seeds and the same real-sample budget.
set -euo pipefail
cd "$(dirname "$0")/.."
root=${1:-outputs/state}
shift || true
if [[ $# == 0 ]]; then set -- 42 43 44; fi
for seed in "$@"; do
  for method in ppo bptt supermimic supertrack; do
    rate=.001
    if [[ $method == ppo ]]; then rate=.0003; fi
    ./gap train --method "$method" --steps 512 --batch 1024 --interval 64 --seed "$seed" \
      --lr "$rate" --output "$root/$method-$seed"
  done
done
