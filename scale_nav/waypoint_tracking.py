"""Numpy-only body-frame waypoint propagation and obstacle-blind tracking."""

import numpy as np


def update_waypoint(old, odometry, observation):
    """Shift the previous endpoint by measured body motion, then correct with current RGB."""
    if old is None:
        return observation.copy()
    x, y = old - odometry[:2]
    c, s = np.cos(odometry[2]), np.sin(odometry[2])
    propagated = np.array([x * c + y * s, -x * s + y * c])
    return 0.92 * propagated + 0.08 * observation


def track(point):
    """Obstacle-blind waypoint tracking at 4 Hz, with clockwise-positive yaw."""
    x, y = point
    angle = np.arctan2(y, max(x, 0.02))
    speed = min(0.14, 0.30 * np.linalg.norm(point))
    return np.array(
        [
            speed * max(0, np.cos(angle)),
            np.clip(0.55 * speed * np.sin(angle), -0.05, 0.05),
            np.clip(0.58 * angle, -0.23, 0.23),
        ]
    )


def sector_projection(point, radius=1.75, half_angle=0.65):
    """Constrain a goal estimate to the demonstration envelope in the initial frame."""
    a = np.clip(np.arctan2(point[1], point[0]), -half_angle, half_angle)
    ray = np.array([np.cos(a), np.sin(a)])
    return ray * max(radius, point @ ray)


def rotate(point, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([point[0] * c - point[1] * s, point[0] * s + point[1] * c])


TRACKERS = ("carry", "start", "sector", "slow", "range", "gate", "close")


def bounded_waypoint(old, odometry, yaw, observation, kind):
    """Retain a displacement and an endpoint in the reset frame, in metres."""
    if kind not in (*TRACKERS[1:], "lead"):
        raise ValueError("Unknown tracking rule")

    def project(point):
        if kind == "gate":
            return point.copy()
        return sector_projection(point, half_angle=np.pi if kind == "range" else 0.65)

    if old is None:
        pos = np.zeros(2)
        goal = project(observation)
    else:
        pos, goal = old
        pos = pos + rotate(odometry[:2], yaw - odometry[2])
        measured = pos + rotate(observation, yaw)
        alpha = 0.04 if kind == "slow" else 0.08
        if kind == "close":
            # Give a near view more weight than a distant one.
            alpha = 0.05 + 0.20 * np.clip(1.5 - np.linalg.norm(goal - pos), 0, 1)
        goal = (1 - alpha) * goal + alpha * measured
        if kind != "start":
            goal = project(goal)
    # Lower bound on remaining distance to any endpoint in the range prior.
    allow_stop = np.linalg.norm(pos) >= 1.75 - 0.75
    return (pos, goal), rotate(goal - pos, -yaw), allow_stop


def near_next_step(waypoint, odometry):
    """Test proximity after the confirmation delay at the last measured velocity."""
    velocity = rotate(odometry[:2], -odometry[2])
    speed = np.linalg.norm(velocity)
    if speed > 0.18:
        velocity *= 0.18 / speed
    return np.linalg.norm(waypoint - velocity) <= 0.75
