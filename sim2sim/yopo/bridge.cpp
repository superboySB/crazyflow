// Synchronous bindings to the pinned YOPO-Simple C++ simulator.
#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <Eigen/Geometry>
#include <quadrotor_simulator/Quadrotor.h>
#include <uav_utils/geometry_utils.h>
#include "HGDO.h"
#include "maps.hpp"
#include "sensor_simulator.cuh"

#define ONE_G 9.81
#include "control.hpp"

namespace py = pybind11;
using Eigen::Vector3d;
using raycast::GridMap;
using raycast::Vector3f;
using raycast::Vector3i;

void checkCuda(cudaError_t);
bool intersects(GridMap&, Vector3f, float, int*);

// GridMap uploads the map during construction. Keep a digest of these exact
// bytes including the origin and shape, without another copy of the map.
static thread_local std::string current_digest;
void hashMap(const std::vector<int>& voxels, Vector3f origin, Vector3i shape) {
    auto sha = py::module_::import("hashlib").attr("sha256")();
    sha.attr("update")(py::bytes(reinterpret_cast<const char*>(&origin), sizeof(origin)));
    sha.attr("update")(py::bytes(reinterpret_cast<const char*>(&shape), sizeof(shape)));
    sha.attr("update")(py::memoryview::from_memory(voxels.data(), voxels.size()*sizeof(int)));
    current_digest = sha.attr("hexdigest")().cast<std::string>();
}

class Scene {
    std::unique_ptr<GridMap> grid;
    raycast::CameraParams camera;
    int* hit = nullptr;

public:
    std::string digest;
    Scene(int seed, int type) {
        auto config = YAML::LoadFile("/sim/upstream/Simulator/src/config/config.yaml");
        config["tree_file"] = "/sim/upstream/Simulator/" + config["tree_file"].as<std::string>();
        float resolution = config["resolution"].as<float>();
        // Match the float division and integer truncation in test_simulator_cuda.cpp.
        double scale = 1 / resolution;
        mocka::Maps::BasicInfo info;
        info.sizeX = config["x_length"].as<int>() * scale;
        info.sizeY = config["y_length"].as<int>() * scale;
        info.sizeZ = config["z_length"].as<int>() * scale;
        info.seed = seed;
        info.scale = scale;
        info.cloud.reset(new pcl::PointCloud<pcl::PointXYZ>());
        mocka::Maps map;
        map.setParam(config);
        map.setInfo(info);
        map.generate(type);
        if (info.cloud->empty()) throw std::runtime_error("empty point cloud");
        auto c = config["camera"];
        camera.fx = c["fx"].as<float>();
        camera.fy = c["fy"].as<float>();
        camera.cx = c["cx"].as<float>();
        camera.cy = c["cy"].as<float>();
        camera.image_width = c["image_width"].as<int>();
        camera.image_height = c["image_height"].as<int>();
        camera.max_depth_dist = c["max_depth_dist"].as<float>();
        camera.normalize_depth = c["normalize_depth"].as<bool>();
        if (c["pitch"].as<float>() != 0 || config["depth_fps"].as<int>() != 33)
            throw std::runtime_error("unexpected native camera settings");
        grid = std::make_unique<GridMap>(info.cloud, resolution, config["occupy_threshold"].as<int>());
        digest = current_digest;
        checkCuda(cudaMalloc(&hit, sizeof(int)));
    }

    ~Scene() {
        grid->freeGridMap();
        cudaFree(hit);
    }

    py::array_t<float> depth(Vector3d p, Eigen::Vector4d q) {
        cudaMat::SE3<float> pose(q.w(), q.x(), q.y(), q.z(), p.x(), p.y(), p.z());
        cv::Mat image;
        raycast::renderDepthImage(grid.get(), &camera, pose, image);
        py::array_t<float> data({image.rows, image.cols});
        std::memcpy(data.mutable_data(), image.data, data.nbytes());
        return data;
    }

    std::pair<bool, bool> contact(Vector3d p, float radius) {
        Vector3f position(p.x(), p.y(), p.z());
        bool center = grid->mapQueryHost(position) == 1;
        bool envelope = intersects(*grid, position, radius, hit);
        return {center, envelope};
    }
};

class Aircraft {
    QuadrotorSimulator::Quadrotor quad;
    HGDO observer{0.02};
    Vector3d previous = Vector3d::Zero();
    Command command{};

public:
    Aircraft() {
        // Match the launch position, starting from trimmed hover so both
        // rollouts have the same state and no ROS startup or takeoff transient.
        auto state = quad.getState();
        state.x << 0, 0, 2;
        state.motor_rpm.setConstant(std::sqrt(quad.getMass() * quad.getGravity()
                                    / (4 * quad.getPropellerThrustCoefficient())));
        quad.setState(state);
        quad.setExternalForce(Vector3d::Zero());
        quad.setExternalMoment(Vector3d::Zero());
        // NetworkControl::pub_SO3_command
        command.kR[0] = command.kR[1] = 1.5f;
        command.kR[2] = 1.f;
        command.kOm[0] = command.kOm[1] = 0.13f;
        command.kOm[2] = 0.1f;
        command.qw = 1;
        command.force[2] = quad.getMass() * quad.getGravity();
    }

    void control(Vector3d desired, double yaw) {
        // NetworkControl::network_cmd_callback, STATUS_READY, HGDO enabled.
        Vector3d disturbance, force;
        Eigen::Quaterniond att;
        observer.HGDO_ext_force_ob(previous, quad.getState().v, disturbance);
        previous = get_Q_from_ACC(quad.getMass(), desired - disturbance, yaw, att, force);
        command.qx = att.x();
        command.qy = att.y();
        command.qz = att.z();
        command.qw = att.w();
        for (int i=0; i<3; ++i) command.force[i] = force[i];
    }

    void advance() {
        for (int i = 0; i < 10; ++i) {
            auto control = getControl(quad, command);
            auto rpm = control.rpm;
            for (auto value : control.rpm)
                if (!std::isfinite(value)) throw std::runtime_error("non-finite motor RPM");
            quad.setInput(rpm[0], rpm[1], rpm[2], rpm[3]);
            quad.step(0.001);
        }
    }

    py::tuple state() const {
        auto s = quad.getState();
        return py::make_tuple(s.x, s.v, Eigen::Vector4d(Eigen::Quaterniond(s.R).coeffs()));
    }

    double radius() const {
        return quad.getArmLength() + quad.getPropRadius();
    }
};

PYBIND11_MODULE(native, m) {
    py::class_<Scene>(m, "Scene")
        .def(py::init<int,int>())
        .def_readonly("digest", &Scene::digest)
        .def("contact", &Scene::contact)
        .def("depth", &Scene::depth);
    py::class_<Aircraft>(m, "Aircraft")
        .def(py::init<>())
        .def("state", &Aircraft::state)
        .def("control", &Aircraft::control)
        .def("advance", &Aircraft::advance)
        .def_property_readonly("radius", &Aircraft::radius);
}
