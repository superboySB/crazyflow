#!/usr/bin/env bash
# Reproduce the matched-budget body-rate experiments. All runs go through Docker.
set -euo pipefail
cd "$(dirname "$0")/.."

mode=${1:-help}
case "$mode" in
  help|-h|--help)
    cat <<'HELP'
GPU=7 bash scripts/compare.sh scratch   训练 PPO、教师和学生、SuperMimic、SuperTrack、BPTT
GPU=7 bash scripts/compare.sh extra     复用教师最佳权重，并另训低噪声教师和学生
GPU=7 bash scripts/compare.sh warm      从共同的角速度初值训练 PPO、SuperMimic、SuperTrack 和 BPTT
EVAL_GPU=cpu bash scripts/compare.sh eval
EVAL_GPU=cpu bash scripts/compare.sh eval student rlstudent-low

默认目录为 outputs/compare。重跑时可将 COMPARE_DIR 设为 outputs/ 下的新目录。
先执行 scratch。eval 使用各 RGB 策略的 last.npz，转换初值取 best.npz，默认也测试已训练的额外学生。
训练使用 GPU，评测优先使用 EVAL_GPU，均未设置时使用 CPU。
HELP
    exit 0 ;;
  scratch|extra|warm|eval) shift ;;
  *) echo "用法见 bash scripts/compare.sh --help" >&2; exit 2 ;;
esac
if [[ "$mode" != eval && $# != 0 ]]; then
  echo "仅 eval 接受模型名称" >&2
  exit 2
fi

root=${COMPARE_DIR:-outputs/compare}
if [[ "$root" != outputs/* || "/$root/" == */../* ]]; then
  echo "COMPARE_DIR 必须位于 outputs/ 下" >&2
  exit 2
fi
common=(--batch 512 --val-batch 512 --interval 100 --height .066 --domain 1.24 --max-roll 40)
lower_bounds=(--height-min .05 --domain-min .85)

train_rl() {
  local name=$1
  shift
  ./gap python -m zuanfeng.rl "${common[@]}" "${lower_bounds[@]}" \
    --epochs 3 --minibatches 2 --output "$root/$name" "$@"
}

train_student() {
  train_rl "$1" --method dagger --seed "$2" --teacher "$root/$3.npz" \
    --steps 1600 --lr .0008 --noise .012
}

case "$mode" in
  scratch)
    # 3,200 batches per method, split evenly between the teacher and its student.
    train_rl ppo --method ppo --seed 174 --steps 3200 --lr .00018 --noise .095
    train_rl teacher --method teacher --seed 174 --steps 1600 --lr .0002 --noise .055
    train_student rlstudent 174 teacher/last
    for method in supermimic supertrack; do
      name=sm1
      if [[ $method == supertrack ]]; then name=st1; fi
      ./gap python -m zuanfeng.supermimic --method "$method" "${common[@]}" "${lower_bounds[@]}" \
        --init random-rate --seed 174 --steps 3200 --lr .00022 --noise .04 \
        --horizon 10 --model-updates 8 --warmup 64 --min-roll 0 --heading-jitter 0 \
        --output "$root/$name"
    done
    # train.py's adapt stage already uses the same 0.05 and 0.85 lower bounds.
    ./gap train "${common[@]}" --init random-rate --stage adapt --seed 174 \
      --steps 3200 --lr .00036 --tracking 1 --clearance .025 --alignment 0 \
      --remat --heading-jitter 0 --output "$root/r1a"
    ;;
  extra)
    train_student student 174 teacher/best
    train_rl teacher-low --method teacher --seed 176 --steps 1600 --lr .000046 --noise .018
    train_student rlstudent-low 176 teacher-low/last
    ;;
  warm)
    ./gap convert --output "$root/converted"
    init=$root/converted/best.npz
    args=(--batch 512 --val-batch 1024 --interval 100 --seed 410 --height-min .053 --height .056
          --domain-min .96 --domain 1.36 --max-roll 40 --steps 2600 --init "$init")
    ./gap python -m zuanfeng.rl "${args[@]}" --method ppo --lr .000004 --noise .009 --output "$root/warm-ppo"
    ./gap python -m zuanfeng.supermimic "${args[@]}" --lr .000012 --noise .015 --output "$root/warm-sm"
    ./gap python -m zuanfeng.supermimic --method supertrack "${args[@]}" --lr .000012 --noise .015 --output "$root/warm-st"
    ./gap train --init "$init" --stage speed5 --max-roll 40 --steps 2600 --seed 410 --batch 512 \
      --lr .000038 --tracking .008 --output "$root/c1"
    ;;
  eval)
    if (($# == 0)); then
      set -- ppo rlstudent sm1 r1a
      for name in student rlstudent-low st1; do
        if [[ -s "$root/$name/last.npz" ]]; then set -- "$@" "$name"; fi
      done
    fi
    for name in "$@"; do
      case "$name" in
        ppo|rlstudent|sm1|st1|r1a|student|rlstudent-low|converted|warm-ppo|warm-sm|warm-st|c1) ;;
        *) echo "未知 RGB 策略 $name" >&2; exit 2 ;;
      esac
      weights=last.npz
      if [[ $name == converted ]]; then weights=best.npz; fi
      GPU=${EVAL_GPU:-${GPU:-cpu}} ./gap evaluate --checkpoint "$root/$name/$weights" \
        --camera mujoco --actor jax --seed 652611 --episodes 512 --batch 32 \
        --height .055 --domain 1 --max-roll 40 --output "$root/eval/$name"
    done
    ;;
esac
