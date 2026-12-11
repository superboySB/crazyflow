"""Prepare a physically consistent, fixed Crazyflie variant of the RATM flight.

Only preprocessing uses NumPy/SciPy. Training loads the resulting local NPZ and
uses JAX; this module never imports Torch or an NDM checkout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, Slerp


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _smooth(x, sigma):
    if sigma <= 0:
        return x
    radius = int(np.ceil(3 * sigma))
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.concatenate((np.repeat(x[:1], radius, 0), x, np.repeat(x[-1:], radius, 0)))
    return np.stack([np.convolve(padded[:, i], kernel, mode="valid") for i in range(x.shape[1])], 1)


def _fill_gaps(t, x):
    """The official 1.5 capture-period threshold and linear gap interpolation."""
    period = float(np.median(np.diff(t)))
    gaps = np.flatnonzero(np.diff(t) > 1.5 * period)
    if not len(gaps):
        return t, x
    ts, xs, last = [], [], 0
    for i in gaps:
        count = int(round((t[i + 1] - t[i]) / period)) - 1
        weight = np.arange(1, count + 1)[:, None] / (count + 1)
        ts.extend((t[last : i + 1], t[i] + weight[:, 0] * (t[i + 1] - t[i])))
        xs.extend((x[last : i + 1], x[i] + weight * (x[i + 1] - x[i])))
        last = i + 1
    return np.concatenate((*ts, t[last:])), np.concatenate((*xs, x[last:]))


def load_official_poses(path, dt=0.01, min_height=0.5, smooth=0.012):
    """Port the official input preprocessing, returning quaternion xyzw."""
    with np.load(path, allow_pickle=False) as data:
        t, p, q = (np.asarray(data[k], dtype=np.float64) for k in ("t", "p", "quat"))
        gates = (
            np.asarray(data["gates"], dtype=np.float64) if "gates" in data else np.zeros((0, 12))
        )
    if t.ndim != 1 or len(t) < 3 or p.shape != (len(t), 3) or q.shape != (len(t), 4):
        raise ValueError("expected converted RATM fields t(n), p(n,3), quat_wxyz(n,4)")
    if not (
        np.isfinite(t).all()
        and np.isfinite(p).all()
        and np.isfinite(q).all()
        and (np.diff(t) > 0).all()
    ):
        raise ValueError("reference timestamps and poses must be finite and timestamps increasing")
    if np.any(np.linalg.norm(q, axis=1) < 1e-10):
        raise ValueError("zero quaternion in input reference")
    q[1:] *= np.cumprod(np.where(np.sum(q[1:] * q[:-1], axis=1) < 0, -1.0, 1.0))[:, None]
    original_samples = len(t)
    t, pq = _fill_gaps(t, np.concatenate((p, q), 1))
    sigma = smooth / float(np.median(np.diff(t)))
    p, q = _smooth(pq[:, :3], sigma), _smooth(pq[:, 3:], sigma)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    air = np.flatnonzero(p[:, 2] > min_height)
    if len(air) < 2:
        raise ValueError(f"reference has no flight above {min_height} m")
    times = np.arange(t[air[0]], t[air[-1]], dt)
    positions = np.stack([np.interp(times, t, p[:, axis]) for axis in range(3)], 1)
    quaternions = Slerp(t, Rotation.from_quat(q[:, [1, 2, 3, 0]]))(times).as_quat()
    return {
        "t": times - times[0],
        "p": positions,
        "q": quaternions,
        "gates": gates,
        "raw_samples": original_samples,
        "filled_samples": len(t),
        "source_air_start_s": float(t[air[0]]),
    }


def _normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def _attitude(force, yaw):
    z = _normalize(force)
    # This construction preserves the heading of body x exactly while allowing
    # its roll/pitch to follow the required small-aircraft force, rather than
    # keeping the physically incompatible tilt of the large racing drone.
    y_heading = np.stack((-np.sin(yaw), np.cos(yaw), np.zeros_like(yaw)), -1)
    x = _normalize(np.cross(y_heading, z))
    y = _normalize(np.cross(z, x))
    return np.stack((x, y, z), -1)


def _body_rates(R, dt):
    w = np.zeros((len(R), 3), dtype=np.float64)
    w[1:-1] = Rotation.from_matrix(np.swapaxes(R[:-2], -1, -2) @ R[2:]).as_rotvec() / (2 * dt)
    w[0] = Rotation.from_matrix(R[0].T @ R[1]).as_rotvec() / dt
    w[-1] = Rotation.from_matrix(R[-2].T @ R[-1]).as_rotvec() / dt
    return w


def prepare_reference(
    input_path, *, spatial_scale=0.25, time_scale=4.0, dt=0.01, drone="cf21B_500", yaw_smooth=0.15
):
    if spatial_scale <= 0 or time_scale <= 0 or dt <= 0:
        raise ValueError("spatial_scale, time_scale and dt must be positive")
    # Import locally: there is no simulator/renderer construction during data
    # preparation, and all parameter values come from this Crazyflow checkout.
    from crazyflow.dynamics import Dynamics, load_params

    params = load_params(Dynamics.first_principles, drone, xp=np)
    mass = float(np.asarray(params["mass"]).reshape(-1)[0])
    gravity = np.asarray(params["gravity_vec"], dtype=np.float64)
    drag = np.asarray(params["drag_matrix"], dtype=np.float64)
    max_thrust = 4 * float(np.asarray(params["thrust_max"]).reshape(-1)[0])
    original = load_official_poses(input_path, dt=dt)
    original_time = original["t"] * time_scale
    times = np.arange(0, original_time[-1] + dt * 1e-6, dt)
    t_source = times / time_scale
    # Retiming a piecewise-linear 100 Hz position and differentiating it twice
    # creates artificial acceleration/torque impulses at its knot boundaries.
    # A C2 spline keeps the recorded path while providing consistent derivatives.
    path = CubicSpline(original["t"], original["p"], axis=0, bc_type="natural")
    p_raw = path(t_source)
    origin = original["p"][0]
    anchor = np.array([0.0, 0.0, 1.0])
    p = anchor + spatial_scale * (p_raw - origin)
    old_R = Rotation.from_quat(original["q"]).as_matrix()
    old_yaw = np.unwrap(np.arctan2(old_R[:, 1, 0], old_R[:, 0, 0]))
    yaw = np.interp(t_source, original["t"], old_yaw)
    yaw = _smooth(yaw[:, None], yaw_smooth / dt)[:, 0]
    v = spatial_scale / time_scale * path(t_source, 1)
    a = spatial_scale / time_scale**2 * path(t_source, 2)
    force = mass * (a - gravity)
    # Body-frame anisotropic drag depends weakly on the sought orientation.
    # Solve that fixed point, then record the actual residual; no simulator
    # interaction or policy optimization occurs here.
    R = _attitude(force, yaw)
    for _ in range(64):
        v_body = np.einsum("nji,nj->ni", R, v)
        drag_world = np.einsum("nij,nj->ni", R, np.einsum("ij,nj->ni", drag, v_body))
        force = mass * (a - gravity) - drag_world
        R = _attitude(force, yaw)
    q = Rotation.from_matrix(R).as_quat()
    q[1:] *= np.cumprod(np.where(np.sum(q[1:] * q[:-1], axis=1) < 0, -1.0, 1.0))[:, None]
    w = _body_rates(R, dt)
    thrust = np.sum(force * R[..., :, 2], -1)
    u = np.concatenate((thrust[:, None], w), -1)
    v_body = np.einsum("nji,nj->ni", R, v)
    drag_world = np.einsum("nij,nj->ni", R, np.einsum("ij,nj->ni", drag, v_body))
    force_residual = mass * (a - gravity) - drag_world - thrust[:, None] * R[..., :, 2]
    acceleration_reconstructed = (thrust[:, None] * R[..., :, 2] + drag_world) / mass + gravity
    wdot = np.gradient(w, dt, axis=0)
    J = np.asarray(params["J"], dtype=np.float64)
    rigid_body_torque = np.einsum("ij,nj->ni", J, wdot) + np.cross(w, np.einsum("ij,nj->ni", J, w))
    # Static native-allocation check uses the actual controller geometry and
    # thrust-to-torque conversion, before its saturation/low-thrust shutdown.
    from crazyflow.control.core import load_fn_params as load_control_params
    from crazyflow.control.mellinger import body_rate2force_torque, force_torque2rotor_vel

    allocation = load_control_params(force_torque2rotor_vel, drone, xp=np)
    controller = load_control_params(body_rate2force_torque, drone, xp=np)
    arm = float(np.asarray(allocation["L"]).reshape(-1)[0])
    yaw_lever = float(np.asarray(allocation["thrust2torque"]).reshape(-1)[0])
    mixing = np.asarray(allocation["mixing_matrix"])
    motor_min = float(np.asarray(allocation["thrust_min"]).reshape(-1)[0])
    motor_max = float(np.asarray(allocation["thrust_max"]).reshape(-1)[0])
    motor_forces = (
        thrust[:, None] + (rigid_body_torque / np.array([arm, arm, yaw_lever])) @ mixing
    ) / 4
    thrust_coefs = np.asarray(params["rpm2thrust"]).reshape(-1, 3)[0]
    k0, k1, k2 = thrust_coefs
    static_rpm = (-k1 + np.sqrt(k1 * k1 + 4 * k2 * np.maximum(motor_forces - k0, 0))) / (2 * k2)
    torque_coefs = np.asarray(params["rpm2torque"]).reshape(-1, 3)[0]
    static_motor_torques = (
        torque_coefs[0] + torque_coefs[1] * static_rpm + torque_coefs[2] * static_rpm**2
    )
    actual_yaw_torque = static_motor_torques @ mixing[2]
    pwm_max = float(np.asarray(controller["pwm_max"]).reshape(-1)[0])
    kw = np.asarray(controller["kw"])
    pwm_torque_scale = np.array(
        [
            2 * motor_max * arm / pwm_max,
            2 * motor_max * arm / pwm_max,
            4 * motor_max * yaw_lever / pwm_max,
        ]
    )
    required_rate_offset = rigid_body_torque / (pwm_torque_scale * kw)
    required_rate_setpoint = w + required_rate_offset
    required_pwm = required_rate_offset * kw
    allocation_pass = bool(np.all((motor_forces >= motor_min) & (motor_forces <= motor_max)))
    rate_servo_pass = bool(
        np.all(np.abs(required_rate_offset) <= np.array([6.0, 6.0, 3.0]))
        and np.all(np.abs(required_rate_setpoint) <= 20)
        and np.all(np.abs(required_pwm) <= np.asarray(controller["torque_pwm_max"]))
    )
    gates = original["gates"].copy()
    if gates.size:
        gates[:, :3] = anchor + spatial_scale * (gates[:, :3] - origin)
    from crazyflow import __file__ as package_file

    parameter_path = Path(package_file).parent / "dynamics" / "first_principles" / "params.toml"
    metadata = {
        "task": "Crazyflie adapted RATM trajectory tracking; gates are visualization only",
        "source": "Race Against the Machine / autonomous flight-01a-ellipse",
        "source_license": "CC BY 4.0",
        "source_sha256": _sha256(input_path),
        "upstream_preprocessing": {
            "capture_hz": 275,
            "gap_threshold_periods": 1.5,
            "gaussian_sigma_s": 0.012,
            "air_min_height_m": 0.5,
            "control_dt_s": dt,
            "original_samples": original["raw_samples"],
            "filled_samples": original["filled_samples"],
            "processed_original_frames": len(original["p"]),
        },
        "adaptation": {
            "spatial_scale": spatial_scale,
            "time_scale": time_scale,
            "source_origin": origin.tolist(),
            "destination_anchor": anchor.tolist(),
            "position_formula": "anchor + spatial_scale * (p_source(t/time_scale) - p_source(0))",
            "position_retiming_interpolation": (
                "C2 natural cubic spline; analytic first/second derivatives"
            ),
            "yaw": "retimed original heading; roll/pitch reconstructed from required force",
            "additional_yaw_gaussian_sigma_s": yaw_smooth,
            "drag_orientation_fixed_point_iterations": 64,
            "reference_rpm_reset": "four equal RPMs providing reference FF collective thrust",
        },
        "physics": {
            "drone": drone,
            "mass_kg": mass,
            "drag_matrix": drag.tolist(),
            "gravity_m_s2": gravity.tolist(),
            "max_collective_thrust_N": max_thrust,
            "parameter_file": "crazyflow/dynamics/first_principles/params.toml",
            "parameter_sha256": _sha256(parameter_path),
        },
        "feasibility": {
            "frames": len(p),
            "duration_s": float(times[-1]),
            "top_speed_m_s": float(np.linalg.norm(v, axis=1).max()),
            "peak_acceleration_m_s2": float(np.linalg.norm(a, axis=1).max()),
            "min_height_m": float(p[:, 2].min()),
            "minimum_thrust_N": float(thrust.min()),
            "maximum_thrust_N": float(thrust.max()),
            "maximum_thrust_fraction": float(thrust.max() / max_thrust),
            "maximum_abs_body_rate_rad_s": float(np.abs(w).max()),
            "maximum_force_residual_N": float(np.linalg.norm(force_residual, axis=1).max()),
            "maximum_acceleration_residual_m_s2": float(
                np.linalg.norm(acceleration_reconstructed - a, axis=1).max()
            ),
            "peak_rigid_body_torque_Nm": np.max(np.abs(rigid_body_torque), axis=0).tolist(),
            "native_allocation_motor_force_range_N": [
                float(motor_forces.min()),
                float(motor_forces.max()),
            ],
            "native_allocation_motor_force_bounds_N": [motor_min, motor_max],
            "native_allocation_bounds_pass": allocation_pass,
            "maximum_required_native_p_rate_offset_rad_s": np.max(
                np.abs(required_rate_offset), axis=0
            ).tolist(),
            "native_p_rate_offset_and_pwm_bounds_pass": rate_servo_pass,
            "native_allocation_vs_physical_yaw_torque_peak_difference_Nm": float(
                np.max(np.abs(actual_yaw_torque - rigid_body_torque[:, 2]))
            ),
            "collective_and_rate_bounds_pass": bool(
                thrust.min() >= 0 and thrust.max() <= max_thrust and np.abs(w).max() <= 20
            ),
            "scope": (
                "Continuous force alignment, rigid-body torque under native static allocation, "
                "and P-servo rate/PWM bounds; ignores rotor gyroscopic/reaction terms and motor "
                "lag and is not sufficient to prove closed-loop feasibility."
            ),
        },
    }
    arrays = {
        k: np.asarray(value, dtype=np.float32)
        for k, value in {
            "t": times,
            "p": p,
            "q": q,
            "v": v,
            "w": w,
            "a": a,
            "u": u,
            "gates": gates,
        }.items()
    }
    return arrays, metadata


def load_reference(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def main(argv=None):
    if not Path("/.dockerenv").exists():
        raise SystemExit("Run preprocessing inside racing/run.sh (Docker).")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--spatial-scale", type=float, default=0.25)
    parser.add_argument("--time-scale", type=float, default=4.0)
    parser.add_argument("--yaw-smooth", type=float, default=0.15)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--drone", default="cf21B_500")
    args = parser.parse_args(argv)
    arrays, metadata = prepare_reference(
        args.input,
        spatial_scale=args.spatial_scale,
        time_scale=args.time_scale,
        dt=args.dt,
        drone=args.drone,
        yaw_smooth=args.yaw_smooth,
    )
    if not all(
        metadata["feasibility"][k]
        for k in (
            "collective_and_rate_bounds_pass",
            "native_allocation_bounds_pass",
            "native_p_rate_offset_and_pwm_bounds_pass",
        )
    ):
        raise ValueError(f"Adapted reference exceeds command bounds: {metadata['feasibility']}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)
    metadata["processed_reference_sha256"] = _sha256(args.output)
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata["feasibility"], indent=2))


if __name__ == "__main__":
    main()
