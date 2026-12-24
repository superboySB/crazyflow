#!/usr/bin/env bash
# Run from the repository root, in the environment described by aer/SETUP.md.
set -euo pipefail
root="${AER:?Set AER to a directory on the data drive}"
out="${RUN:-$root/runs/doors}"
data="$out/survey"
text="${TEXT:-aer/assets/prompts.pt}"
export JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
mkdir -p "$out"

evaluate() {
    python -m aer.evaluate "$@" --layout mixed --count 1024 --text "$text" --out "$out/scores"
}

case "${1:-replay}" in
  replay)
    evaluate aer/assets/tiny-fork.pt aer/assets/tiny-bc.pt --split test shift
    tape="$out/scores/assets-tiny-fork-test-normal-mixed.npz"
    python -m aer.audit "$tape"
    python -m aer.movie --flight "$tape" --pairs 2 5 6 26 --out "$out/doors.mp4" --device cuda
    ;;
  ablate)
    evaluate aer/assets/tiny-fork.pt aer/assets/tiny-bc.pt --split test \
        --modes hide unseen swap blank mono delay noise swap_tangent swap_query
    evaluate aer/assets/tiny-fork.pt aer/assets/tiny-bc.pt --split shift --modes hide
    ;;
  data)
    python -m aer.data --out "$data" --batch 1024 --batches 16 --survey --mixed
    python -m aer.forks --data "$data" --count 2048
    ;;
  train)
    method="${2:-fork}"
    seed="${3:-0}"
    variant="${4:-tiny}"
    run="$out/$variant-$method-$seed"
    case "$method" in
      fork) options=(--mode fork) ;;
      bc) options=(--mode fork_bc) ;;
      no-forward) options=(--mode fork --fork-weight 0) ;;
      *) echo "Expected fork, bc or no-forward" >&2; exit 2 ;;
    esac
    python -m aer.train --data "$data" --text "$text" --out "$run" --variant "$variant" \
        "${options[@]}" --seed "$seed" --batch 192 --frames 3 --lr 0.00035 --aux 0.18 \
        --steps 18000 --every 1000
    python -m aer.evaluate "$run/best.pt" --layout mixed --text "$text" \
        --count 512 --split validation --out "$out/scores"
    if [[ $method == fork ]]; then
        python -m aer.probe --checkpoints "$run/best.pt" --forks "$data/forks-validation.npz" \
            --device cuda --out "$run/probe.json"
    fi
    ;;
  test)
    shift
    if (( $# == 0 )); then echo "Supply one or more training checkpoints" >&2; exit 2; fi
    evaluate "$@" --split test shift
    ;;
  *) echo "Use replay, ablate, data, train or test" >&2; exit 2 ;;
esac
