// Headless binding to VegickenYe/gcopter_zuanfeng, revision 7fae119.
// Solve one quintic spline and sample the flat outputs at 150 Hz.
#include <iostream>
#include "gcopter/spline_sfc_optimizer.hpp"

using Eigen::Vector3d;
using gcopter::PolyhedronH;

static PolyhedronH box(double lo, double hi) {
    PolyhedronH bounds(6, 4);
    bounds << -1, 0, 0, lo, 1, 0, 0, -hi,
               0,-1, 0, -1, 0, 1, 0, -1,
               0, 0,-1, -1, 0, 0, 1, -1;
    return bounds;
}

// Input positions are relative to the aperture. Edges are unit outward
// normals (ny, nz) with plane offset b in ny*y + nz*z <= b.
extern "C" double solve(const double *initial, const double *edges, int count,
                        double *out) {
    Eigen::Matrix3d start = Eigen::Matrix3d::Zero(), finish = start;
    start.col(0) = Eigen::Map<const Vector3d>(initial);
    start.col(1) = Eigen::Map<const Vector3d>(initial + 3);
    finish(0, 0) = 1.5;
    finish(0, 1) = 1.8;

    PolyhedronH hole(count + 2, 4);
    hole.row(0) << -1, 0, 0, -0.12;
    hole.row(1) <<  1, 0, 0, -0.12;
    for (int i = 0; i < count; ++i)
        hole.row(i + 2) << 0, edges[3*i], edges[3*i+1], 0.08 - edges[3*i+2];
    gcopter::PolyhedraH corridor{box(-3, -0.08), hole, box(0.08, 3)};
    Eigen::VectorXd bounds(5), weights(5), physics(6);
    bounds << 3.0, 6.0, 1.2, 0.05, 0.7753;
    weights << 1e6, 1e4, 1e4, 1e5, 1e5;
    physics << 0.0434, 9.81, 0.021643637770852733, 0.02477138502714662, 0, 1e-4;
    gcopter::SplineSFCOptimizer planner;
    if (!planner.setup(200.0, start, finish, corridor, 1.0, 0.005, 12,
                       bounds, weights, physics))
        return 0;
    gcopter::SplineSFCOptimizer::SplineType spline;
    if (!std::isfinite(planner.optimize(spline, 1e-5, false)) ||
        !spline.isInitialized() || spline.getDuration() < 1.28)
        return -1;

    flatness::FlatnessMap flat;
    flat.reset(physics[0], physics[1], physics[2], physics[3], physics[4], physics[5]);
    using D = SplineTrajectory::Deriv;
    auto &curve = spline.getTrajectory();
    for (int tick = 0; tick <= 192; ++tick) {
        const double t = tick / 150.0;
        Vector3d p = curve.evaluate(t, D::Pos), v = curve.evaluate(t, D::Vel);
        Vector3d a = curve.evaluate(t, D::Acc), j = curve.evaluate(t, D::Jerk);
        Vector3d omega;
        Eigen::Vector4d q;
        double thrust;
        flat.forward(v, a, j, 0.0, 0.0, thrust, q, omega);
        Eigen::Map<Eigen::Matrix<double, 17, 1>> row(out + tick * 17);
        row << p, v, a, q.tail<3>(), q[0], omega, thrust;
    }
    return spline.getDuration();
}
