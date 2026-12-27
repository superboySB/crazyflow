#!/usr/bin/env bash
# Run complete stages through the same immutable Docker mount as individual jobs.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
command=$1
shift
if [[ $* == --help || $* == -h ]]; then
  exec ./dani help
fi
case "$command" in
  train-all)
    base=${1:-outputs/runs}
    [[ ! -e $base ]] || { echo "$base 已存在，请改用新的结果目录。" >&2; exit 1; }
    [[ -f outputs/maps.npz ]] || CF_DEVICE=cpu ./dani maps
    CF_DEVICE=cpu ./dani difficulty --out "$base/difficulty.json"
    ./dani train --out "$base/route"
    ./dani train --out "$base/robust" --objective robust
    ./dani train --out "$base/depth" --mode depth
    ./dani distill --teachers "$base/robust" --out "$base/vision" --mode vision
    ./dani train --out "$base/small" --envs 2048 --chunks 4
    ./dani distill --teachers "$base/robust" --out "$base/imu" --mode imu
    ./dani scale --out "$base/scale.json"
    ./dani train --out "$base/transfer" --transfer --objective robust
    for student in vision imu; do
      ./dani train --out "$base/${student}_rl" --mode "${student}_rl" \
        --priors "$base/$student" --objective robust
    done
    ;;
  compare)
    export CF_DEVICE=cpu
    base=${1:-release}
    target=${2:-outputs}
    [[ -f outputs/maps.npz ]] || ./dani maps
    ./dani evaluate --root "$base" --out "$target/test"
    ./dani evaluate --guard-test --root "$base" --out "$target/guard"
    ./dani explore --scores "$target/guard" --out "$target/guard.html"
    ./dani stress --root "$base" --out "$target/stress"
    ./dani shifts --root "$base" --out "$target/shifts"
    ./dani explore --scores "$target/test" --out "$target/explorer.html"
    ./dani curves --root "$base" --scores "$target/test" --stress "$target/stress" \
      --out "$target/plots"
    ;;
  gallery)
    export CF_DEVICE=cpu
    src=${1:-outputs/test}
    dest=${2:-outputs/movies}
    replay() { ./dani play --scores "$src" --out "$dest" "$@"; }
    replay --run route_11 --cases forest-low forest-mid forest-high \
      maze-low maze-mid maze-high racing-low
    replay --run route_11 --cases racing-mid --gif
    replay --run fixed5 --cases racing-mid
    replay --run robust_11 --domain storm --cases forest-high maze-high racing-mid
    replay --run mpc --cases maze-high
    replay --run vision_11 --cases racing-mid
    replay --run vision_rl_11 --domain storm --cases racing-mid
    base=$(dirname "$src")
    src="$base/guard"
    if [[ -f $src/outcomes.npz ]]; then
      replay --run transfer_11 --domain gust --cases racing-mid
      replay --run center_guard_11 --domain gust --cases racing-mid
    fi
    src="$base/shifts"
    if [[ -f $src/outcomes.npz ]]; then
      replay --run mpc --domain lag80 --cases maze-high
      replay --run mpc --domain lag80pred --cases maze-high
      ./dani delay --scores "$src" --out "$dest"
    fi
    ;;
esac
