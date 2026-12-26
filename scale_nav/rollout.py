"""Swept collisions and mandatory STOP evaluation from the ScaleNav flight harness."""

import numpy as np

from .geometry import to_habitat, wrap

# Rounded up from per-axis maxima of the 2,460 training demonstrations.
LIMITS = np.array([0.18, 0.065, 0.26])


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
