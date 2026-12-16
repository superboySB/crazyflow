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
