#!/usr/bin/env bash
# Offline rebuild from a local image that already has matching JAX and MuJoCo wheels.
set -euo pipefail
cd "$(dirname "$0")/.."
base=${GAP_BASE:?set GAP_BASE to an existing local runtime image}
[[ $base =~ ^[a-zA-Z0-9_.:/-]+$ ]] || exit 2
docker image inspect "$base" >/dev/null
{
  printf 'FROM %s\n' "$base"
  cat <<'EOF'
WORKDIR /opt/crazyflow
RUN python -m pip uninstall -y crazyflow && find /opt/crazyflow -mindepth 1 -maxdepth 1 -exec rm -rf -- {} +
COPY requirements-cpu.lock requirements-gpu.lock ./
ENV PIP_NO_INDEX=1
EOF
  sed -n '/^COPY pyproject/,$p' docker/crazyflow.Dockerfile
} | docker build --network=none -f - -t "${GAP_IMAGE:-crazyflow:dani-zuanfeng}" .
