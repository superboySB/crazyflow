"""Remove ROS transport when compiling the frozen YOPO-Simple files in Docker."""

import re
from pathlib import Path

SOURCE = Path("upstream")
CTRL = SOURCE / "Controller/src"
SIM = SOURCE / "Simulator/src"
BUILD = Path("generated")
BUILD.mkdir(exist_ok=True)


def section(text, start, end):
    begin = text.index(start)
    return text[begin : text.index(end, begin)]


def generate(name, source):
    target = BUILD / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source)


# Retain the actual odometry, depth, PVA, primitive selection, control and yaw
# callbacks. Replace the ROS topics and visualisation/timing with local objects.
ros = (SOURCE / "YOPO/test_yopo_ros.py").read_text()
planner = (
    "from threading import Lock\nfrom types import SimpleNamespace\n"
    + section(ros, "import cv2", "from control_msg")
    + section(ros, "from policy.yopo_network", "try:")
    + "\n\nclass PositionCommand:\n"
    "    TRAJECTORY_STATUS_READY = 1\n\n"
    "    def __init__(self):\n"
    "        self.position = SimpleNamespace()\n"
    "        self.velocity = SimpleNamespace()\n"
    "        self.acceleration = SimpleNamespace()\n\n\n"
    + section(ros, "class YopoNet:", "        # ros publisher")
    + section(ros, "    def callback_odometry", "    def visualize_trajectory")
    + section(ros, "    def warm_up", "def parser")
)
planner = re.sub(
    r"^ +(?:rospy\.init_node|control_msg\.header|self\.(?:ctrl_pub|visualize_trajectory|print_time)).*\n",
    "",
    planner,
    flags=re.MULTILINE,
)
generate(
    "planner.py",
    planner.replace("self.odom = Odometry()", "self.odom = None").replace(
        "weight, weights_only=True", "weight, weights_only=True, map_location=self.device"
    ),
)

# ROS-independent functions from the native controller and simulator.
quad = CTRL / "so3_quadrotor_simulator/src"
simulator = (quad / "quadrotor_simulator_so3.cpp").read_text()
network = (CTRL / "so3_control/src/NetworkControl.cpp").read_text()
generate(
    "control.hpp",
    section(simulator, "typedef struct _Control", "typedef struct _Disturbance")
    + section(simulator, "static Control\ngetControl", "static void\ncmd_callback")
    + section(network, "Eigen::Vector3d NetworkControl::get_Q_from_ACC", "// 世界系")
    .replace("NetworkControl::", "")
    .replace("mass_", "mass")
    .replace("get_Q_from_ACC(", "get_Q_from_ACC(double mass, "),
)
generate(
    "HGDO.h",
    (CTRL / "so3_control/include/so3_control/HGDO.h")
    .read_text()
    .replace('#include "ros/ros.h"', ""),
)
generate(
    "Quadrotor.cpp",
    (quad / "dynamics/Quadrotor.cpp")
    .read_text()
    .replace("#include <ros/ros.h>", "")
    .replace('"ode/boost/numeric/odeint.hpp"', "<boost/numeric/odeint.hpp>"),
)
generate(
    "maps.hpp",
    (SIM / "include/maps.hpp")
    .read_text()
    .replace(
        "#include <pcl_conversions/pcl_conversions.h>",
        "#define ROS_ERROR(msg) throw std::runtime_error(msg)",
    ),
)
# Upstream starts one process per map. Reclaim the Perlin sort buffer after
# each seed because a worker can generate many maps in one process.
generate(
    "maps.cpp",
    (SIM / "src/maps.cpp")
    .read_text()
    .replace(
        "std::vector<double>* v = new std::vector<double>;",
        "std::vector<double> values; auto *v = &values;",
    ),
)
generate(
    "sensor_simulator.cuh",
    (SIM / "include/sensor_simulator.cuh")
    .read_text()
    .replace("opencv2/opencv.hpp", "opencv2/core.hpp"),
)
generate(
    "cuda_toolkit/se3.cuh",
    (SIM / "include/cuda_toolkit/se3.cuh")
    .read_text()
    .replace('#include "./helper_math.h"', "#include <cuda_runtime.h>"),
)
generate("cuda_toolkit/matrix.cuh", (SIM / "include/cuda_toolkit/matrix.cuh").read_text())

# Hash the exact voxel map before upload. Keep the original CUDA algorithms and
# memory layout, but fail loudly if a CUDA allocation, transfer or kernel fails.
sensor = (SIM / "src/sensor_simulator.cu").read_text()
sensor = sensor.replace(
    "        cudaMalloc((void **)&map_cuda_",
    "        hashMap(h_map, origin, grid_size);\n        cudaMalloc((void **)&map_cuda_",
)
sensor = re.sub(
    r"^( +)(cuda(?:Malloc(?:Managed)?|Memcpy|DeviceSynchronize)\(.*\));",
    r"\1checkCuda(\2);",
    sensor,
    flags=re.MULTILINE,
)
generate("sensor.cu", sensor)
