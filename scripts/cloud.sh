#!/usr/bin/env bash
# Keep outputs separate from code. No git metadata, home files or local caches are transferred.
set -euo pipefail
cd "$(dirname "$0")/.."
server=${GAP_SERVER:-tencent-231}
remote=${GAP_DIR:-projects/dani-zuanfeng-rate}
[[ $server =~ ^[a-zA-Z0-9][a-zA-Z0-9@_.-]*$ && $remote =~ ^[a-zA-Z0-9][a-zA-Z0-9_./-]*$ && $remote != *..* ]] || exit 2
case ${1:-} in
  push)
    scripts/initial.sh
    scripts/initial.sh attitude
    ssh "$server" "mkdir -p $remote/outputs"
    rsync -az --exclude='__pycache__' --exclude='*.pyc' --exclude='.pytest_cache' \
      .dockerignore README.md LICENSE assets config crazyflow docker docs gap pyproject.toml \
      requirements-{cpu,gpu}.lock scripts tests zuanfeng "$server:$remote/"
    rsync -az outputs/{initial,attitude}.npz "$server:$remote/outputs/"
    ;;
  pull)
    mkdir -p outputs/zuanfeng
    rsync -az --exclude='.cache' "$server:$remote/outputs/" outputs/zuanfeng/
    ;;
  *) echo 'Usage: scripts/cloud.sh push|pull' >&2; exit 2 ;;
esac
