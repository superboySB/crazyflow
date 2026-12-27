#!/bin/bash
set -euo pipefail
root=${CF_CODE:-/work}
src=${CF_UPSTREAM:-$root/outputs/upstream}
skrl=${CF_SKRL:-$root/outputs/skrl}
export PYTHONPATH="$root:$skrl:$src/exts/MARL_mav_carry_ext:${PYTHONPATH:-}"
mode=$1
shift
task=Isaac-flycrane-payload-decentralized-hovering-v0
case "$mode" in
  train|original) set -- "$src/scripts/skrl/train.py" --task="$task" --headless --algorithm=MAPPO --num_envs=4096 --seed=17 "$@" ;;
  gui) set -- -m experiment.play "$src/scripts/skrl/play.py" --task="$task" --algorithm=MAPPO --control_mode=ACCBR "$@" ;;
  movie) export MPLBACKEND=Agg; set -- -m experiment.play "$src/scripts/skrl/play.py" --task="$task" --algorithm=MAPPO --control_mode=ACCBR --headless --video --video_length=1000 "$@" ;;
  evaluate) export CF_HORIZON=${CF_HORIZON:-2000}
     set -- -m experiment.play "$src/scripts/skrl/play.py" --task="$task" --algorithm=MAPPO --control_mode=ACCBR --headless --num_envs=1024 --seed=86214 "$@" ;;
  search) export CF_HORIZON=${CF_HORIZON:-640} CF_OUTPUT=${CF_OUTPUT:-design2048}
     set -- -m experiment.play "$src/scripts/skrl/play.py" --task="$task" --algorithm=MAPPO --control_mode=ACCBR --headless --num_envs=2048 --seed=43 --checkpoint search "$@" ;;
  export) set -- -m experiment.export "$@" ;;
  python) ;;
  *) exit 2;;
esac
exec /isaac-sim/python.sh "$@"
