#!/usr/bin/env bash
# Materialize an immutable teacher from history, or check a copy synced to the server.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p outputs
case ${1:-initial} in
  initial)
    target=outputs/initial.npz
    source=dcaa066f25f66d4fa97801e1c0b132db5556afab:assets/rgb2/robustgru.npz
    hash=538c5dea35ca9a44575727169b893131750cacd08dd94220da790a01869da0c9 ;;
  attitude)
    target=outputs/attitude.npz
    source=82a54e24d16808d9fdb656bb63a254b4592a8f71:assets/policy.npz
    hash=b5b13e01471fd2bc1aa1de739d37925d99a8b024cd71ce91f2245402d36caa32 ;;
  *) echo 'Usage: scripts/initial.sh [initial|attitude]' >&2; exit 2 ;;
esac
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
