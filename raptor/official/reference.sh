#!/usr/bin/env bash
# Reproduce upstream inference independently. No changes to the normal image or host Python.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"/../..
if [[ -z ${CF_IMAGE:-} ]];then
  source scripts/common.sh
  CF_DEVICE_REQUEST=cpu
  cf_image
fi
dest=${OFFICIAL_OUTPUT:-outputs/official}
mkdir -p "$dest"
docker run --rm --init --read-only --user "$(id -u):$(id -g)" \
  -v "$PWD:/work:ro" -v "$(realpath "$dest"):/out" -w /work \
  --tmpfs /tmp:rw,exec -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 \
  -e JAX_PLATFORMS=cpu -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
  --entrypoint /bin/bash "$CF_IMAGE" -ec '
    python -m pip install --no-deps --no-cache-dir --disable-pip-version-check \
      --only-binary=:all: --require-hashes -q --target /tmp/upstream \
      -r raptor/official/reference.lock
    PYTHONPATH=/tmp/upstream:/work python -m raptor.official.reference --output /out
  '
