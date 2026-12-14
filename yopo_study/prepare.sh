#!/bin/bash
# Extract only the native simulator and the original pair of policies.
set -euo pipefail
cd "$(dirname "$0")"
ref=961dea95ffe161fdae2304bfdf40e63aa98fd06b
if ! git cat-file -e "$ref^{commit}" 2>/dev/null; then
    git fetch --no-tags origin "$ref"
fi
mkdir -p outputs
git -C "$(git rev-parse --show-toplevel)" archive "$ref" \
    sim2sim/yopo assets/yopo/jax/policy.pth assets/yopo/original/epoch50.pth \
    assets/yopo/original/LICENSE | tar -xf -
