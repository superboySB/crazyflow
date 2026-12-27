#!/bin/bash
# Shared launcher for the NVIDIA runtime. Version pin covers both Sim and Lab.
kit_image() {
  [[ ${ACCEPT_EULA:-} == Y ]] || cf_die '请先阅读 NVIDIA Isaac Sim 许可。接受条款后设置 ACCEPT_EULA=Y。'
  local digest=sha256:37846608ff5d7738c7b47a4a3d0def85070c35d2ecf18ba5f2616270bb7cea4e
  local expected=sha256:88a0b4cdd3ea78789a69f456022b9925ab35aa81ef6ff45a8743b1c81f42aa7a
  KIT_IMAGE=$expected
  if ! docker image inspect "$expected" >/dev/null 2>&1;then
    docker pull --platform linux/amd64 "nvcr.io/nvidia/isaac-lab@$digest"
    docker image inspect "$expected" >/dev/null
  fi
  scripts/fetch.sh
  mkdir -p outputs/{.kit-home,.kit-shaders,.kit-optix,runs}
  kit_opts=(--rm --init --shm-size=6g --user "$(id -u):$(id -g)" --gpus "${CF_GPUS:-device=0}"
    -e NVIDIA_DRIVER_CAPABILITIES=all -e ACCEPT_EULA=Y -e OMNI_KIT_ACCEPT_EULA=YES -e PRIVACY_CONSENT=N
    -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1
    -v "$PWD:/work:ro" -v "$PWD/outputs:/work/outputs" -v "$PWD/outputs/.kit-home:/root"
    -v "$PWD/outputs/.kit-shaders:/isaac-sim/kit/cache/nv_shadercache" -v "$PWD/outputs/.kit-optix:/var/tmp" \
    -w /work/outputs/runs --entrypoint /bin/bash)
  if [[ $command_name == gui ]];then
    [[ -n ${DISPLAY:-} && -d "${CF_XSOCKET:-/tmp/.X11-unix}" ]] || cf_die "GUI 需要可用的 X11 显示。"
    kit_opts+=(-e DISPLAY -v "${CF_XSOCKET:-/tmp/.X11-unix}:/tmp/.X11-unix:ro")
    if [[ -f ${XAUTHORITY:-$HOME/.Xauthority} ]];then
      kit_opts+=(-e XAUTHORITY=/tmp/display-auth -v "${XAUTHORITY:-$HOME/.Xauthority}:/tmp/display-auth:ro")
    fi
  fi
}
kit_run() {
  docker run "${kit_opts[@]}" "$KIT_IMAGE" /work/scripts/native.sh "$@"
}
