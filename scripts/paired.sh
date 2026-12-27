#!/usr/bin/env bash
# Run each scheduled rollout once. Preserve budget exhaustion like any other failure.
set -euo pipefail
cd "$(dirname "$0")"/..
mkdir -p outputs/runs
export CF_MAX_ATTEMPTS=64
for tag in eadp pure;do
  seeds=(7291 7409 8191)
  options=(--guidance 1.5 --guided_steps 1)
  prefix=''
  if [[ $tag == pure ]];then
    seeds=(7291 3407 4903)
    options=(--guidance 0)
    prefix=pure-
  fi
  for seed in "${seeds[@]}";do
    for task in valve cabinet peg;do
      if [[ $tag == pure && $seed != 7291 && $task != peg ]];then continue;fi
      variants=(official learned fixed)
      for mode in "${variants[@]}";do
        label=$prefix$mode-$task-$seed
        command=original
        observer=${CF_OBSERVER:-/work/release/selected.npz}
        [[ $mode != official ]] && command=evaluate
        [[ $mode == fixed ]] && observer=fixed
        echo "$label"
        log=outputs/runs/$label.log
        [[ ! -e outputs/runs/$label ]] || { echo "Existing run $label" >&2; exit 1; }
        if ! CF_OBSERVER=$observer CF_SEED=$seed ./dani "$command" "$task" --disturb "${options[@]}" \
          --output_dir /outputs/runs/"$label" >"$log" 2>&1;then
          grep -q 'Attempt budget exhausted (64)' "$log" || { tail -20 "$log" >&2; exit 1; }
        fi
      done
    done
  done
done
CF_DEVICE=cpu ./dani python -m experiment.pairs
