#!/usr/bin/env bash
# Compile a generated header in the SITL build image. Compare actions and GRU states to JAX.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"/../..
if [[ -z ${CF_IMAGE:-} ]];then
  source scripts/common.sh
  CF_DEVICE_REQUEST=cpu
  cf_image
fi
model=${1:-release/official/raptor.npz}
[[ -f "$model" ]] || { echo "Cannot find model $model" >&2; exit 1; }
out=${OFFICIAL_OUTPUT:-outputs/official}
mkdir -p "$out"
scratch=$(mktemp -d "$out/export.XXXXXXXX")
trap 'rm -f -- "$scratch/policy.hpp" "$scratch/probes.bin"; rmdir -- "$scratch"' EXIT
options=(--rm --init --read-only --network none --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,exec
  -e HOME=/tmp -v "$PWD:/work:ro" -w /work)
docker run "${options[@]}" -v "$(realpath "$scratch"):/probe" \
  -v "$(realpath "$model"):/input.npz:ro" -e JAX_PLATFORMS=cpu -e PYTHONDONTWRITEBYTECODE=1 \
  -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 "$CF_IMAGE" \
  python -m raptor.official.check_export
docker run "${options[@]}" -v "$(realpath "$scratch"):/probe:ro" \
  --entrypoint /bin/bash "${CXX_IMAGE:-crazyflow:raptor-sitl}" -ec '
    g++ -std=c++11 -O2 -Wall -Wextra -Werror -pedantic -fno-fast-math -ffp-contract=off \
      -I/probe raptor/official/check_export.cpp -o /tmp/check
    /tmp/check < /probe/probes.bin
  '
