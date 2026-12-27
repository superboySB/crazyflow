#!/usr/bin/env bash
# Shared by the task launcher and the measurement / identification CLI.
CF_ROOT=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
CF_OUTPUTS=$(realpath -m -- "$CF_ROOT/outputs")
CF_DEVICE_REQUEST=${CF_DEVICE:-auto}
cf_die() { printf '%s\n' "$*" >&2; exit 1; }

cf_image() {
  command -v docker >/dev/null || cf_die '需要可用的 Docker Engine。'
  docker info >/dev/null 2>&1 || cf_die '无法访问 Docker Engine，请检查服务及使用权限。'
  mkdir -p "$CF_OUTPUTS"
  case "$CF_DEVICE_REQUEST" in
    auto) if [[ -c /dev/nvidiactl || -c /dev/dxg ]]; then CF_BACKEND=gpu; else CF_BACKEND=cpu; fi ;;
    cpu|gpu) CF_BACKEND=$CF_DEVICE_REQUEST ;;
    *) cf_die 'CF_DEVICE 只能是 auto、cpu 或 gpu。' ;;
  esac
  CF_IMAGE="crazyflow:thu-$CF_BACKEND"
  # The GPU image contains all CPU dependencies. Reuse it for offline tests and fitting.
  if [[ $CF_BACKEND == cpu && ${1:-} != setup ]] &&
      ! docker image inspect "$CF_IMAGE" >/dev/null 2>&1 &&
      docker image inspect crazyflow:thu-gpu >/dev/null 2>&1; then
    CF_IMAGE=crazyflow:thu-gpu
  fi
  if [[ ${1:-} == setup ]] || ! docker image inspect "$CF_IMAGE" >/dev/null 2>&1; then
    docker build --build-arg "BACKEND=$CF_BACKEND" -f "$CF_ROOT/.devcontainer/Dockerfile" \
      -t "$CF_IMAGE" "$CF_ROOT"
  fi
  CF_RUN_ARGS=(--rm --init --shm-size=2g --user "$(id -u):$(id -g)"
    -v "$CF_ROOT:/work:ro" -v "$CF_OUTPUTS:/work/outputs" -v "$CF_OUTPUTS:/outputs"
    -w /work -e "JAX_COMPILATION_CACHE_DIR=/outputs/.cache/jax-$(id -u)"
    -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1)
}

cf_runtime() {
  cf_image "$@"
  CF_DEVICE=cpu
  if [[ $CF_BACKEND == gpu ]]; then
    if docker run --rm --gpus "${CF_GPUS:-device=0}" -e JAX_PLATFORMS=cuda "$CF_IMAGE" \
        python -c 'import jax; print(jax.devices("gpu")); (jax.numpy.ones(4)+1).block_until_ready()' >&2; then
      CF_DEVICE=gpu
    elif [[ $CF_DEVICE_REQUEST == gpu ]]; then
      cf_die 'GPU 探测失败，请检查驱动和 NVIDIA Container Toolkit。'
    else
      printf 'GPU 探测失败，使用 CPU。\n' >&2
    fi
  fi
}

cf_container_cpu() {
  docker run "${CF_RUN_ARGS[@]}" -e JAX_PLATFORMS=cpu "$CF_IMAGE" "$@"
}

cf_container() {
  if [[ $CF_DEVICE == gpu ]]; then
    docker run "${CF_RUN_ARGS[@]}" --gpus "${CF_GPUS:-device=0}" -e JAX_PLATFORMS=cuda "$CF_IMAGE" "$@"
  else
    cf_container_cpu "$@"
  fi
}

cf_to_host() {
  local path=${1:?path required}
  case "$path" in
    /outputs) path=$CF_OUTPUTS ;;
    /outputs/*) path="$CF_OUTPUTS/${path#/outputs/}" ;;
    /*) ;;
    *) path="$CF_ROOT/$path" ;;
  esac
  path=$(realpath -m -- "$path")
  case "$path" in "$CF_OUTPUTS"|"$CF_OUTPUTS/"*) printf '%s\n' "$path";;
    *) cf_die "文件必须放在项目 outputs/ 内：$1";; esac
}
cf_to_container() {
  local path
  path=$(cf_to_host "$1") || return
  if [[ $path == "$CF_OUTPUTS" ]]; then printf '/outputs\n';
  else printf '/outputs/%s\n' "${path#"$CF_OUTPUTS/"}"; fi
}
