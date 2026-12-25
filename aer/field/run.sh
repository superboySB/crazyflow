#!/usr/bin/env bash
# Both independent checkouts are read-only. Only the data volume is writable.
set -euo pipefail

fail() {
    printf '%s\n' "$*" >&2
    exit 2
}

usage='bash aer/field/run.sh torch|sim cpu|6|7 python ...'
[[ $# -ge 3 ]] || fail "$usage"
case "$1" in
    sim)   image=${NAV_IMAGE:-scale-nav:sim} ;;
    torch) image=${NAV_TORCH_IMAGE:-scale-nav:field-torch} ;;
    *) fail "$usage" ;;
esac
case "$2" in
    cpu) device=(-e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= -e JAX_PLATFORMS=cpu) ;;
    6|7) device=(--gpus "device=$2" -e "NVIDIA_VISIBLE_DEVICES=$2" -e CUDA_VISIBLE_DEVICES=0) ;;
    *) fail "$usage" ;;
esac
program=$3
shift 3

aer=$(realpath "$(dirname "${BASH_SOURCE[0]}")/../..")
companion=$(realpath -e "${NAV_COMPANION:-$aer/../scale-nav-39ca5980}")
pin=39ca5980cbe8a19fe6b389bbcc1dbff0d5911886
if [[ -e "$companion/.git" ]]; then
    [[ $(git -C "$companion" rev-parse HEAD) == "$pin" ]] || fail "Expected scale-nav at $pin"
fi
# Check code and physics parameters in both Git checkouts and offline git archives.
digest=$(
    cd "$companion"
    LC_ALL=C find crazyflow scale_nav scripts -type f \
        \( -name '*.py' -o -name '*.toml' -o -name '*.xml' \) -print0 |
        LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1
)
[[ $digest == 3ee4f43948560b9cf2a2aace53c66c254db200aebee5483d4641d7902f8dec3e ]] ||
    fail "Changed or incomplete companion code. Use the clean scale-nav commit $pin."

[[ ${NAV_ROOT:-} == /* && $NAV_ROOT != / ]] || fail 'Set NAV_ROOT to an absolute data directory.'
root=$(realpath -m "$NAV_ROOT")
runs=${NAV_RUNS:-$root/runs}
[[ $runs == /* ]] || fail 'NAV_RUNS must be an absolute directory.'
runs=$(realpath -m "$runs")
[[ $root != / && $runs != / ]] || fail 'Do not use the filesystem root.'
mkdir -p "$root"/{data,tmp,cache,refs,models,envs} "$runs"

paths=/nav/src:/nav/aer-src:/nav/refs/ScaleNav/src:/nav/refs:/nav/envs/teacher
paths+=:/nav/refs/open_solved_jepa/src:/nav/refs/SADL/src/model:/nav/envs/latent:/nav/envs/gs
exec docker run --rm --pull=never --init -i --read-only --network host --log-driver=none \
    --user "$(id -u):$(id -g)" --shm-size=4g "${device[@]}" \
    -v "$companion:/nav/src:ro" -v "$aer:/nav/aer-src:ro" -w /nav/src \
    -v "$root/refs:/nav/refs:ro" -v "$root/envs:/nav/envs:ro" \
    -v "$root/data:/nav/data" -v "$root/models:/nav/models" -v "$runs:/nav/runs" \
    -v "$root/cache:/nav/cache" -v "$root/tmp:/nav/tmp" -v "$root/tmp:/tmp" \
    -e USER=nav -e HOME=/nav/cache -e TMPDIR=/nav/tmp -e XDG_CACHE_HOME=/nav/cache \
    -e JAX_COMPILATION_CACHE_DIR=/nav/cache/jax -e CUDA_CACHE_PATH=/nav/cache/cuda \
    -e TRITON_CACHE_DIR=/nav/cache/triton -e TORCH_HOME=/nav/cache/torch \
    -e HF_HOME=/nav/cache/hf -e MPLCONFIGDIR=/nav/cache/matplotlib \
    -e SCALENAV_ROOT=/nav/refs/ScaleNav -e SCALENAV_NAVMESHES=/nav/data/interior/navmeshes \
    -e PYTHONPATH="$paths" -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 \
    -e SCIPY_ARRAY_API=1 -e XLA_PYTHON_CLIENT_PREALLOCATE=false \
    -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=1 \
    --entrypoint "$program" "$image" "$@"
