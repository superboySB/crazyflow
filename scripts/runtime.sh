#!/bin/bash
# Sourced by ./dani
image=crazyflow:umi
case "$command_name" in
 help|-h|--help) cat <<'USAGE'
./dani setup                         构建官方环境，获取固定版本源码与权重
./dani models                        下载并检查三个官方权重
./dani original cabinet              原版 MuJoCo 推理，任务可选 cabinet / peg / valve
./dani gui peg --guidance 1.5 --guided_steps 1
./dani evaluate valve --disturb      加载学习的扰动补偿器
./dani movie valve DIR --out FILE   按记录姿态和腕部图像录制
./dani compare                       回放插销任务三种方案的腕部画面
./dani physics                      原版 MuJoCo 的已知力核验
./dani paired                       重跑 42 个有风试验并汇总
./dani suite --dry-run              显示训练矩阵
./dani report                       在留出集上评测扰动补偿器
./dani setup-jax                     构建 JAX 训练环境
./dani train [选项]                  训练扰动补偿器
./dani tensorboard release           在本机 6006 端口查看日志
./dani test                          离线测试
./dani identify --help               独立 Crazyflie 辨识工具
USAGE
 exit ;;
 paired) exec scripts/paired.sh ;;
 setup) docker build -t "$image" -f .devcontainer/umi.Dockerfile .
        scripts/fetch.sh
        ./dani models
        exit ;;
 models) mkdir -p outputs/models
   docker run --rm --init --user "$(id -u):$(id -g)" -v "$PWD/outputs/models:/models" \
     -v "$PWD/scripts/models.sha256:/models.sha256:ro" -w /models "$image" bash -euc '
     if sha256sum -c /models.sha256 2>/dev/null; then exit; fi
     curl --retry 6 -fLS --continue-at - https://huggingface.co/LeCAR-Lab/umi-on-air_checkpoints/resolve/e9a551726c5c55f5d187706a0671151d95e9226e/checkpoints.tar.gz -o checkpoints.tar.gz
     echo "996118e79d3a4355a369fd35a71d27559d1d1fcdc200cd03d6ca9ccb96b3aad0  checkpoints.tar.gz" | sha256sum -c -
     tar --no-same-permissions --no-same-owner --wildcards -xzf checkpoints.tar.gz "checkpoints/*/checkpoints/latest.ckpt"
     sha256sum -c /models.sha256
     rm checkpoints.tar.gz'
   exit ;;
 physics) scripts/fetch.sh; docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/work:ro" -v "$PWD/outputs:/work/outputs" -w /work "$image" python -m experiment.physics; exit ;;
 movie|compare) docker run --rm --network none --user "$(id -u):$(id -g)" --gpus "${CF_GPUS:-device=0}" -e NVIDIA_DRIVER_CAPABILITIES=all -e HOME=/tmp -e MUJOCO_GL=egl -v "$PWD:/work:ro" -v "$PWD/outputs:/work/outputs" -w /work "$image" python -m experiment."$command_name" "$@"; exit ;;
 train) cf_runtime; cf_container python -m experiment.train "$@";exit ;;
 original|gui|evaluate) ;;
 *) cf_die "未知操作，请运行 ./dani help" ;;
esac
scripts/fetch.sh
task=${1:-cabinet}
if (( $# ));then shift;fi
case "$task" in peg|cabinet|valve) ;; *) cf_die "官方压缩包只含 cabinet / peg / valve" ;;esac
dir=/tmp/am_mujoco_ws
mkdir -p outputs/{runs,.home}
cache=/outputs/.home
opts=(--rm --init --network none --shm-size=4g --user "$(id -u):$(id -g)"
      --gpus "${CF_GPUS:-device=0}" -e NVIDIA_DRIVER_CAPABILITIES=all -e MUJOCO_GL=egl -e HOME="$cache"
      -v "$PWD:/work:ro" -v "$PWD/outputs:/outputs" -v "$PWD/outputs/upstream:/upstream:ro"
      -v "$PWD/outputs/models:/models:ro" -w /tmp --tmpfs /tmp:exec,rw,size=2g,mode=1777
      -e PYTHONPATH="/work:$dir:$dir/universal_manipulation_interface:$dir/policy_learning:$dir/am_trajectory_controller/src:$dir/am_trajectory_controller/src/planner"
      -e CF_MAX_ATTEMPTS="${CF_MAX_ATTEMPTS:-0}" -e CF_SEED="${CF_SEED:-}" -e CF_SCALE="${CF_SCALE:-1.0}" -e CF_OBSERVER="${CF_OBSERVER:-/work/release/selected.npz}"
      -e WANDB_MODE=disabled -e HF_HUB_OFFLINE=1)
cmd=(xvfb-run -a -s "-screen 0 1280x720x24")
extra=()
if [[ $command_name == gui ]]; then
  [[ -n ${DISPLAY:-} && -d "${CF_XSOCKET:-/tmp/.X11-unix}" ]] || cf_die "GUI 需要可用的 X11 显示"
  opts+=(-e DISPLAY -v "${CF_XSOCKET:-/tmp/.X11-unix}:/tmp/.X11-unix:ro")
  if [[ -f ${XAUTHORITY:-$HOME/.Xauthority} ]]; then
    opts+=(-e XAUTHORITY=/tmp/display-auth -v "${XAUTHORITY:-$HOME/.Xauthority}:/tmp/display-auth:ro")
  fi
  cmd=()
  extra+=(--use_3d_viewer)
fi
cmd+=(python -m experiment.official "$command_name")
docker run "${opts[@]}" "$image" bash -euc '
  (cd /models && grep -F "umi_$1/" /work/scripts/models.sha256 | sha256sum -c -)
  shift
  cp -a /upstream/am_mujoco_ws /tmp/
  cd /tmp/am_mujoco_ws/policy_learning
  exec "$@"' run "$task" "${cmd[@]}" --task_name "uam_$task" --ckpt_dir "/models/checkpoints/umi_$task" \
     --output_dir "/outputs/runs/$command_name-$task" --num_rollouts 1 "${extra[@]}" "$@"
