#!/usr/bin/env bash
# Run from the trajectory directory. Only committed headers enter the build context.
set -euo pipefail
src="${1:?specify path to gcopter_zuanfeng at 7fae119}"
rev=7fae11908999df717f7b39acb74c669ce2ea36e3
git -C "$src" cat-file -e "$rev^{commit}"
root=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
git -C "$src" archive "$rev" gcopter/include LICENSE | tar -x -C "$work"
cp "$root"/{teacher.Dockerfile,gcopter.cpp,synthesize.py,verify_flights.py} "$work/"
# Use a fresh deterministic engine per SDLP constraint permutation. Without this,
# each process advances a global RNG and scheduling changes candidate acceptance.
sed -i 's/static std::mt19937_64 gen;/std::mt19937_64 gen;/' "$work/gcopter/include/gcopter/sdlp.hpp"
docker build -f "$work/teacher.Dockerfile" -t cf-flight:teacher "$work"
