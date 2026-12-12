#!/usr/bin/env bash
# Same post-initialization optimizer settings for the three control interfaces.
set -euo pipefail
cd "$(dirname "$0")/.."
case ${1:-help} in
  -h|--help|help)
    cat <<'HELP'
GPU=7 ./gap curriculum rate outputs/rate
GPU=7 ./gap curriculum wide outputs/wide
GPU=7 ./gap curriculum attitude outputs/attitude

从 82a54e2 的 RGB 姿态策略开始。rate 先蒸馏实际角速度指令，wide 将目标角限幅
扩到 ±50°，attitude 保留 ±30° 做首阶段对照。所有阶段分别保存 best.npz 和 last.npz。
HELP
    exit 0 ;;
  rate|wide|attitude) mode=$1 ;;
  *) echo '用法见 ./gap curriculum --help' >&2; exit 2 ;;
esac
if [[ $# != 2 || $2 != outputs/* || "/$2/" == */../* || -e $2 ]]; then
  echo '请指定 outputs/ 下尚不存在的输出目录' >&2
  exit 2
fi
out=$2
scripts/initial.sh attitude
init=outputs/attitude.npz
options=()
if [[ $mode == rate ]]; then
  ./gap convert --init "$init" --steps 1600 --seed 302 --batch 512 --interval 100 --output "$out/convert"
  init=$out/convert/best.npz
elif [[ $mode == wide ]]; then
  options=(--wide-attitude)
fi
run_stage() {
  local dir="$out/$1"
  shift
  ./gap train --batch 512 --init "$init" --output "$dir" "$@"
  init=$dir/best.npz
}
run_stage 01 --stage speed5 --max-roll 40 --steps 2600 --seed 410 --lr .000038 --tracking .008 "${options[@]}"
if [[ $mode != attitude ]]; then
  run_stage 02 --stage speed4 --max-roll 44 --steps 3500 --seed 415 --lr .000041 --tracking .004
  run_stage 03 --stage speed4 --max-roll 48 --steps 3600 --seed 427 --lr .000036 --tracking .003
  run_stage 04 --stage speed5 --max-roll 48 --steps 3000 --seed 436 --lr .000022 --tracking .003
  ./gap train --init "$init" --stage speed4 --max-roll 50 --steps 2600 --seed 453 --batch 1024 \
    --lr .000026 --tracking .0015 --edge 1.25 --lat 18 --vx 3.12 --output "$out/05"
fi
