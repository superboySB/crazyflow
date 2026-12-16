#!/usr/bin/env bash
# Install the CPU scene converter entirely in the mounted data volume.
set -euo pipefail
tools="${1:?Pass a writable data-volume directory for Node and splat-transform}"
mkdir -p "$tools"
tools="$(cd "$tools" && pwd -P)"
cd "$tools"
export HOME="$tools/home" TMPDIR="$tools/work" XDG_CACHE_HOME="$tools/cache"
export npm_config_cache="$tools/npm" CUDA_VISIBLE_DEVICES=""
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME"
python - <<'PY'
import hashlib
import shutil
import tarfile
import urllib.request
from pathlib import Path

node = Path("node-v22.17.0-linux-x64")
archive = Path(f"{node}.tar.xz")
sha = "325c0f1261e0c61bcae369a1274028e9cfb7ab7949c05512c5b1e630f7e80e12"
if not archive.exists():
    url = f"https://nodejs.org/dist/v22.17.0/{archive}"
    partial = Path(f"{archive}.part")
    with urllib.request.urlopen(url, timeout=90) as src, partial.open("wb") as dest:
        shutil.copyfileobj(src, dest)
    if hashlib.sha256(partial.read_bytes()).hexdigest() != sha:
        raise ValueError("Unexpected Node archive hash")
    partial.replace(archive)
if hashlib.sha256(archive.read_bytes()).hexdigest() != sha:
    raise ValueError("Unexpected Node archive hash")
if not (node / "bin/npm").exists():
    with tarfile.open(archive) as bundle:
        bundle.extractall(filter="data")
PY
export PATH="$tools/node-v22.17.0-linux-x64/bin:$tools/node_modules/.bin:$PATH"
npm install --prefix "$tools" --ignore-scripts --no-fund --no-audit --save-exact @playcanvas/splat-transform@3.10.1 playcanvas@2.24.4
splat-transform --version
printf 'export PATH="%s/node-v22.17.0-linux-x64/bin:%s/node_modules/.bin:$PATH"\n' "$tools" "$tools"
