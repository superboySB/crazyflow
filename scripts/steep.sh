#!/usr/bin/env bash
# Reproduce the high-roll experiments without changing the simulator or camera.
set -euo pipefail
cd "$(dirname "$0")/.."
case ${1:-help} in
  help|-h|--help)
    cat <<'HELP'
GPU=7 ./gap steep rate outputs/rate
GPU=7 ./gap steep attitude outputs/attitude

每次使用一个新目录。自动从 82a54e2 训练到 ±50°，再补训大倾角并打包为 policy.npz。
已有相应的五阶段结果时，可将已有 best.npz 作为第三个参数直接开始大角度阶段。
HELP
    exit 0 ;;
  rate) base=rate ;;
  attitude) base=wide ;;
  *) echo '用法见 ./gap steep --help' >&2; exit 2 ;;
esac
if [[ $# -lt 2 || $# -gt 3 || $2 != outputs/* || "/$2/" == */../* || -e $2 ]]; then
  echo '请指定 outputs/ 下的新目录' >&2; exit 2
fi
root=$2
if [[ $# == 3 ]]; then
  low=$3
else
  ./gap curriculum "$base" "$root/base"
  low=$root/base/05/best.npz
fi
train_stage() {
  local name=$1 init=$2
  shift 2
  ./gap train --stage speed4 --init "$init" --output "$root/$name" "$@"
}
mid=(--min-roll 34 --max-roll 56 --tracking .00045 --edge 0 --lat 22 --vx 3.15 --vpen .14
     --angle 21 --rates .009 --speed 4.1 --delta .165 --clearance .18 --heading-penalty 1.15 --recovery .35)
fine=(--min-roll 59 --max-roll 67 --batch 512 --steps 5200 --seed 588 --lr .000027
      --tracking .000095 --edge 0 --lat 26 --vx 2.87 --vpen .077 --angle 12 --rates .005 --speed 2.3
      --center 1900 --delta .069 --clearance .23 --reserve .0015 --heading-penalty 1.75 --recovery .3 --no-augment)
upper=(--min-roll 47 --max-roll 61 --batch 512 --steps 4300 --seed 624 --lr .000034
       --tracking .00018 --edge 0 --lat 27 --vx 2.99 --vpen .089 --angle 14 --rates .006 --speed 2.85
       --center 2400 --delta .082 --clearance .21 --reserve .0018 --heading-penalty 1.6 --recovery .3 --no-augment)
lower=(--max-roll 39 --steps 3600 --seed 610 --batch 512 --lr .000031 --tracking .001 --edge .38
       --lat 17 --vx 3.12 --vpen .11 --angle 20 --rates .01 --speed 4.2 --center 3200 --delta .086
       --clearance .2 --reserve .0025 --heading-penalty 1 --recovery .3 --no-augment)
if [[ $base == rate ]]; then
  train_stage rlow "$low" "${lower[@]}"
  train_stage c6 "$low" --max-roll 57 --steps 3600 --seed 478 --batch 1024 --lr .000048 \
    --tracking .0008 --edge 1.6 --lat 14 --vx 3.12
  train_stage rmid "$root/c6/best.npz" --rate-10 "${mid[@]}" --steps 5400 --seed 578 --batch 512 --lr .000061
  # Independent branch from the same ±50° actor.
  train_stage h1 "$low" --min-roll 48 --max-roll 63 --steps 3400 --seed 510 --batch 512 \
    --lr .00009 --tracking .0005 --edge 0 --lat 10 --vx 3.12 --angle 32 --rates .012 \
    --speed 4.8 --delta .65 --clearance .09
  train_stage he2 "$root/h1/best.npz" --min-roll 56 --max-roll 69 --steps 3700 --seed 522 \
    --batch 512 --lr .000067 --tracking .0005 --edge 0 --lat 14 --vx 2.58 --angle 25 \
    --rates .012 --speed 4.5 --delta .32 --clearance .17 --passage
  train_stage rf3 "$root/he2/best.npz" --rate-10 --min-roll 55 --max-roll 69 --steps 4000 \
    --seed 534 --batch 512 --lr .000078 --tracking .00035 --edge 0 --lat 16 --vx 2.85 \
    --angle 26 --rates .013 --speed 4.8 --delta .4 --clearance .14 --recovery .45
  train_stage rf4 "$root/rf3/best.npz" --min-roll 57 --max-roll 69 --steps 4400 --seed 545 \
    --batch 512 --lr .000052 --tracking .00045 --edge 0 --lat 32 --vx 3.23 --vpen .13 \
    --angle 23 --rates .010 --speed 4.0 --delta .16 --clearance .18 --recovery .4 \
    --heading-penalty 2.0 --no-augment
  train_stage rf6 "$root/rf4/best.npz" "${fine[@]}"
  train_stage r50 "$root/rf3/best.npz" "${upper[@]}"
  cuts=(35 50 59)
  actors=("$root/rlow/best.npz" "$root/rmid/best.npz" "$root/r50/best.npz" "$root/rf6/best.npz")
else
  train_stage alow "$low" "${lower[@]}"
  train_stage aw1 "$low" --attitude-80 --min-roll 48 --max-roll 63 --steps 3400 --seed 510 \
    --batch 512 --lr .00009 --tracking .0005 --edge 0 --lat 10 --vx 2.58 --angle 32 \
    --rates .012 --speed 4.8 --delta .65 --clearance .09 --recovery .35
  train_stage am "$root/aw1/best.npz" "${mid[@]}" --steps 4200 --seed 576 --batch 1024 --lr .000043
  train_stage aw2 "$root/aw1/best.npz" --min-roll 55 --max-roll 69 --steps 3900 --seed 522 \
    --batch 512 --lr .000057 --tracking .0004 --edge 0 --lat 18 --vx 2.78 --angle 24 \
    --rates .008 --speed 4.6 --delta .24 --clearance .17 --recovery .35 --heading-penalty 2.0
  train_stage aw3 "$root/aw2/best.npz" --min-roll 57 --max-roll 68 --steps 5400 --seed 551 \
    --batch 512 --lr .000046 --tracking .00025 --edge 0 --lat 24 --vx 3.17 --vpen .16 \
    --angle 23 --rates .008 --speed 4.0 --delta .21 --clearance .18 --recovery .3 --heading-penalty 1.2
  train_stage af "$root/aw3/best.npz" "${fine[@]}"
  train_stage a50 "$root/aw2/best.npz" "${upper[@]}"
  cuts=(35 50 59)
  actors=("$root/alow/best.npz" "$root/am/best.npz" "$root/a50/best.npz" "$root/af/best.npz")
fi
./gap python -m zuanfeng.bundle --thresholds "${cuts[@]}" --models "${actors[@]}" --output "$root/policy.npz"
