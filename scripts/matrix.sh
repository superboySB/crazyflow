#!/usr/bin/env bash
# From the branch root, execute the published recipes and their selection rules.
set -euo pipefail
cd "$(dirname "$0")"/..
unset CF_OUTPUT CF_HORIZON CF_GENERATIONS CF_POPULATION CF_MASS CF_PROBE
runs=outputs/runs
validate() {
  local recipe=$1 step=$2 label=$3
  local logs=("$runs"/logs/skrl/mappo_flycrane_hover/*_"${recipe}"/checkpoints/agent_"${step}".pt)
  if [[ ${#logs[@]} != 1 || ! -f ${logs[0]} ]];then
    echo "Expected a single training run for $recipe. Use an empty output directory." >&2
    exit 1
  fi
  ./dani export "/work/${logs[0]}" "$label.pt"
  CF_OUTPUT="$label-valid" ./dani evaluate --seed 42910 --num_envs 256 --checkpoint "$label.pt"
}
case ${1:-help} in
  train)
    ./dani original --max_iterations 32 agent.agent.experiment.checkpoint_interval=2048 agent.agent.experiment.experiment_name=orig4k
    ./dani train --max_iterations 800 --num_envs 2048 --seed 17 env.debug_vis=false \
      agent.agent.experiment.experiment_name=fast2048 agent.agent.experiment.checkpoint_interval=12800 \
      'agent.agent.learning_rate=[0.0003,0.0005]' agent.models.policy.initial_log_std=-0.8
    ./dani train --max_iterations 400 --num_envs 4096 --seed 17 env.debug_vis=false \
      agent.agent.experiment.experiment_name=wide4096 agent.agent.experiment.checkpoint_interval=6400 \
      'agent.agent.learning_rate=[0.0003,0.0005]' agent.models.policy.initial_log_std=-0.8
    for seed in 43 17 89;do
      suffix="-s$seed"
      if [[ $seed == 43 ]];then suffix="";fi
      CF_GENERATIONS=60 CF_OUTPUT=design2048$suffix ./dani search --num_envs 2048 --seed "$seed"
      CF_GENERATIONS=30 CF_OUTPUT=design4096$suffix ./dani search --num_envs 4096 --seed "$seed"
    done
    ;;
  select)
    for n in 16 32;do validate orig4k "$((n*128))" orig$n;done
    for n in {100..800..100};do validate fast2048 "$((n*128))" fast$n;done
    for n in {50..400..50};do validate wide4096 "$((n*128))" wide$n;done
    CF_DEVICE=cpu ./dani python -m experiment.select
    CF_DEVICE=cpu ./dani python -m experiment.select --recipe wide
    ;;
  evaluate)
    case ${2:-release} in
      release) src=/work/release/models ;;
      local) src=. ;;
      *) echo 'Specify release or local' >&2;exit 2;;
    esac
    for policy in orig fast wide geometric design2048 design4096 design2048-s17 design4096-s17 design2048-s89 design4096-s89;do
      case $policy in
        orig|fast|wide) path="$src/$policy.pt";;
        geometric) path=geometric;;
        design*) path="$src/$policy/best.json";;
      esac
      masses=(1.4)
      if [[ $policy != orig ]];then masses+=(1.2 1.6);fi
      for mass in "${masses[@]}";do
        probe=''
        [[ $mass == 1.4 && $policy != geometric && $policy != *-s* ]] && probe=1
        CF_OUTPUT="$policy-$mass" CF_PROBE=$probe CF_MASS=$mass ./dani evaluate --checkpoint "$path"
      done
    done
    CF_DEVICE=cpu ./dani report --root "$runs"
    ;;
  integral)
    CF_DEVICE=cpu ./dani python -m experiment.integral configs
    for i in 0 1 2 3 4;do
      CF_OUTPUT=tune-$i ./dani evaluate --checkpoint "tune-$i.json" --num_envs 256 --seed 70773
    done
    CF_DEVICE=cpu ./dani python -m experiment.integral select
    for label in plain trimmed;do
      path=/work/release/models/design4096/best.json
      if [[ $label == trimmed ]];then path=trimmed.json;fi
      for mass in 0.8 1.4 2.0;do
        CF_OUTPUT="extra-$label-$mass" CF_MASS=$mass ./dani evaluate --seed 60419 --checkpoint "$path"
      done
    done
    CF_DEVICE=cpu ./dani python -m experiment.integral evaluate
    ;;
  stress)
    for policy in geometric design2048 design2048-s17 design2048-s89 design4096 design4096-s17 design4096-s89;do
      path=geometric
      if [[ $policy != geometric ]];then path=/work/release/models/$policy/best.json;fi
      for mass in 1.4 0.8 2.0;do
        CF_OUTPUT="sweep-$policy-$mass" CF_MASS=$mass ./dani evaluate --seed 17926 --checkpoint "$path"
      done
    done
    CF_DEVICE=cpu ./dani python -m experiment.stress --pack "$runs" --archive outputs/stress.npz
    ;;
  *) echo 'Usage: ./dani matrix train|select|integral|stress|evaluate [release|local]' >&2;exit 2;;
esac
