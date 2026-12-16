"""Closed-loop camera -> policy -> controller. Ground truth stays in the scorer."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .geometry import (
    advance,
    benchmark_camera,
    demo_camera,
    habitat_poses,
    realized,
    to_habitat,
    wrap,
)

# Rounded up from per-axis maxima of the 2,460 training demonstrations.
LIMITS = np.array([0.18, 0.065, 0.26])


@dataclass
class Start:
    xyz: np.ndarray
    quat: np.ndarray
    offset: float
    hfov: float
    instruction: str
    benchmark_pitch: float | None = None
    legacy: bool = False


def xz(pose):
    return np.asarray(pose)[..., :2] * [1, -1]


def first_contact(mesh, start, end):
    """Locate the first exit along a swept segment, including thin gaps."""
    direction = end - start
    direction[3] = wrap(direction[3])
    lo, hi = 0.0, 1.0
    for _ in range(24):
        mid = (lo + hi) / 2
        if mesh.first_collision(xz([start, start + mid * direction])) is None:
            lo = mid
        else:
            hi = mid
    point = start + lo * direction
    point[3] = wrap(point[3])
    return point, lo


def rollout(
    start, policy, camera, mesh, flight, seed, max_steps=200, on_frame=None, *, tof_sensor=None
):
    """Execute a physical command every 250 ms, or terminate immediately on STOP."""
    if max_steps <= 0:
        raise ValueError("Positive step budget required")
    reference = habitat_poses(start.xyz, start.quat)
    floor = mesh.floor_y
    initial = reference.copy()
    initial[2] -= floor
    pose = initial if flight is None else flight.reset(initial)
    if not mesh.contains(xz(pose)):
        raise ValueError("Start outside the walkable navmesh")
    init_error = float(np.linalg.norm(initial[:3] - pose[:3]))
    if init_error > 1e-4:
        raise ValueError("Initial pose drift")
    uses_odometry = getattr(policy, "uses_odometry", False)
    if getattr(policy, "use_tof", False) != (tof_sensor is not None):
        raise ValueError("ToF sensor does not match policy")
    policy.reset(start.instruction, seed=seed)
    poses, commands, timings = [pose], [], []
    path_length = 0.0
    reason = None
    previous = np.zeros(3)
    height_error = 0.0
    elapsed = 0.0
    while True:
        t0 = perf_counter()
        world = pose.copy()
        world[2] += floor
        if start.benchmark_pitch is None:
            optical = demo_camera(world, reference, start.quat, start.offset, start.legacy)
        else:
            optical = benchmark_camera(
                world,
                start.benchmark_pitch,
                start.offset,
                start.quat if not commands else None,
            )
        rgb = camera.rgb(*optical, start.hfov)
        if reason is not None:
            if on_frame is not None:
                on_frame(rgb, poses, reason, elapsed)
            break
        tof = tof_sensor.sense(world) if tof_sensor is not None else None
        t1 = t2 = perf_counter()
        if uses_odometry:
            # Only the sensor sees world pose. Send the last realized body motion.
            odometry = commands[-1]["realized_delta3"] if commands else np.zeros(3)
            decision = policy.act(rgb, previous, odometry=odometry, tof=tof)
        else:
            decision = policy.act(rgb, previous)
        t3 = perf_counter()
        if on_frame is not None:
            on_frame(rgb, poses, "model_stop" if decision.stop else None, elapsed)
        executed_at = perf_counter()
        if decision.stop:
            reason = "model_stop"
            timings.append([t1 - t0, t3 - t2, 0.0])
            break
        action = np.asarray(decision.delta, dtype=float)
        if action.shape != (3,) or not np.isfinite(action).all():
            raise ValueError("Invalid physical command")
        issued = np.clip(action, -LIMITS, LIMITS)
        samples = advance(pose, issued)[None] if flight is None else flight.step(issued)
        trace = np.vstack([pose, samples])
        hit = mesh.first_collision(xz(trace))
        fraction = None
        if hit is not None:
            if hit == 0:
                raise RuntimeError("Previous state is already outside the mesh")
            trace = trace[: hit + 1]
            trace[-1], fraction = first_contact(mesh, trace[-2], trace[-1])
            reason = "collision"
        elif decision.stop_after_action:
            reason = "model_stop_after_action"
        elif len(commands) + 1 >= max_steps:
            reason = "max_steps"
        height_error = max(height_error, float(np.max(np.abs(trace[:, 2] - initial[2]))))
        path_length += float(np.linalg.norm(np.diff(trace[:, :2], axis=0), axis=-1).sum())
        elapsed += 0.25 if hit is None else (hit - 1 + fraction) / (4 * len(samples))
        next_pose = trace[-1]
        commands.append(
            {
                "model_action3": action.tolist(),
                "issued_action3": issued.tolist(),
                "realized_delta3": realized(pose, next_pose).tolist(),
                "clipped": bool(np.any(issued != action)),
                "collision_tick": hit,
                "collision_tick_fraction": fraction,
            }
        )
        if uses_odometry:
            commands[-1].update(waypoint=decision.waypoint.tolist(), base=decision.base.tolist())
            if tof is not None:
                commands[-1]["tof_min_m"] = np.min(tof, axis=(1, 2)).tolist()
        pose = next_pose
        previous = issued.copy()
        poses.append(pose)
        timings.append([t1 - t0, t3 - t2, perf_counter() - executed_at])
    latency = np.array(timings) * 1000
    return {
        "mode": "planar_kinematic" if flight is None else "state_dynamics",
        "stabilized_virtual_camera": True,
        "floor_y_m": floor,
        "initial_error_m": init_error,
        "termination": reason,
        "steps": len(commands),
        "elapsed_s": elapsed,
        "path_length_m": path_length,
        "max_height_error_m": height_error,
        "clipped_steps": sum(c["clipped"] for c in commands),
        "poses": np.array(poses).tolist(),
        "commands": commands,
        "seed": seed,
        "timing_ms": {
            "render_policy_execute": latency.tolist(),
            "median_total": float(np.median(latency.sum(1))),
            "p95_total": float(np.percentile(latency.sum(1), 95)),
        },
    }


def score(task, result, mesh):
    """Evaluate with ScaleNav's semantic contract and mandatory model STOP."""
    from awm.habitat_extensions.semantic_goal import (
        evaluate_semantic_goal,
        navigation_success,
    )

    poses = np.asarray(result["poses"])
    goal = np.array(task["goal_xyz"])[[0, 2]]
    shortest = mesh.distance(xz(poses[0]), goal)
    if not np.isfinite(shortest) or shortest <= 0:
        raise ValueError("Invalid reference distance")
    terminal = poses[-1].copy()
    terminal[2] += result["floor_y_m"]
    pos, yaw = to_habitat(terminal)
    final = mesh.distance(mesh.snap(xz(terminal)), goal)
    if not np.isfinite(final):
        raise ValueError("Disconnected terminal pose")
    detail = evaluate_semantic_goal(
        pos,
        yaw,
        task,
        fallback_radius_m=1.25,
        fallback_distance_m=final,
        require_facing=False,
    )
    success = navigation_success(
        detail,
        stopped_via_model=result["termination"].startswith("model_"),
        require_model_stop=True,
    )
    return {
        "success": success,
        "spl": float(success) * shortest / max(shortest, result["path_length_m"]),
        "reference_distance_m": shortest,
        "final_distance_m": final,
        "semantic": detail,
    }
