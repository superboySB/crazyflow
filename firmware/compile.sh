#!/usr/bin/env bash
# Executed only in the local SITL build container.
set -euo pipefail
cd /build
rev=935addf1d6bec6e955b155494a52e7eb4b750eb3
if [[ ! -d real ]]; then
    git -c http.version=HTTP/1.1 clone --branch v1.18.0 --depth=1 --single-branch \
        --quiet https://github.com/PX4/PX4-Autopilot.git real
fi
cd real
[[ $(git rev-parse HEAD) == "$rev" ]] || { echo "Unexpected PX4 revision" >&2; exit 1; }
# Only the four gitlinks required by this reduced SITL target.
git -c http.version=HTTP/1.1 submodule update --init --jobs=4 --depth=1 \
    src/lib/rl_tools/rl_tools src/modules/mc_raptor/blob \
    src/lib/events/libevents src/lib/heatshrink/heatshrink
git diff --quiet HEAD -- || { echo "Tracked PX4 files differ from the pinned source" >&2; exit 1; }
build=build/px4_sitl_crazyflow
python /work/firmware/prepare.py
header=OFF
variant=$PX4_SLOT
if [[ -f /input/policy.hpp ]]; then header=ON; fi
cmake -S . -B "$build" -G Ninja -DCONFIG=px4_sitl_crazyflow \
    -DEXTERNAL_MODULES_LOCATION=/work/firmware -DCMAKE_BUILD_TYPE=Release -DCF_CUSTOM_HEADER="$header"
cmake --build "$build" --target px4 -j "$JOBS"
mkdir -p "/build/$variant"
cp "$build/bin/px4" "/build/$variant/px4.new"
mv "/build/$variant/px4.new" "/build/$variant/px4"
cp "$build/embedded/manifest.json" "/build/$variant/"
cd "/build/$variant"
for tool in ver param mc_raptor cf_raptor shutdown; do
    ln -sfn px4 "px4-$tool"
done
sha256sum px4
