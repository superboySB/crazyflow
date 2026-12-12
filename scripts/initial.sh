#!/usr/bin/env bash
# Materialize the single warm start used for narrow-gap fine-tuning.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p outputs
target=outputs/initial.npz
source=dcaa066f25f66d4fa97801e1c0b132db5556afab:assets/rgb2/robustgru.npz
hash=538c5dea35ca9a44575727169b893131750cacd08dd94220da790a01869da0c9
if [[ ! -f $target ]]; then
    tmp=$(mktemp outputs/.initial.XXXXXX)
    trap 'rm -f "$tmp"' EXIT
    git show "$source" > "$tmp" || {
        echo "Training requires the git history (git fetch --unshallow) or a synced $target." >&2
        exit 1
    }
    echo "$hash  $tmp" | sha256sum --check --status
    mv "$tmp" "$target"
fi
echo "$hash  $target" | sha256sum --check
