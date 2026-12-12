#!/usr/bin/env bash
set -euo pipefail
python adapt.py
ctrl=upstream/Controller/src
quad=$ctrl/so3_quadrotor_simulator
sim=upstream/Simulator/src
include=(-Igenerated -I"$sim/include" -I/usr/include/{pcl-1.13,eigen3,opencv4})
# PTX is kept for JIT on newer GPUs. BuildKit needs no GPU during docker build.
nvcc --diag-suppress=20012,20015 -arch=compute_75 -code=compute_75 -std=c++17 -O3 -Xcompiler=-fPIC "${include[@]}" -c envelope.cu &
sensor_pid=$!
cxx=(g++ -fPIC -O3 -std=c++17 "${include[@]}" -I"$quad/include" -I"$ctrl/utils/uav_utils/include" -I/usr/local/cuda-12.8/include)
"${cxx[@]}" -c generated/Quadrotor.cpp &
quad_pid=$!
"${cxx[@]}" -c generated/maps.cpp "$sim/src/perlinnoise.cpp" &
map_pid=$!
"${cxx[@]}" $(python -m pybind11 --includes) -c bridge.cpp
wait "$sensor_pid"
wait "$quad_pid"
wait "$map_pid"
g++ -shared -o native.so bridge.o envelope.o maps.o perlinnoise.o Quadrotor.o \
  -L/usr/local/cuda-12.8/lib64 -lcudart_static -ldl -lrt -lpthread \
  -lpcl_io -lpcl_common -lopencv_core -lyaml-cpp
python -c 'import native; from generated.planner import YopoNet'
