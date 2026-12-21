"""Bounded goal updates from body-frame odometry and short-window visual observations."""

from dataclasses import dataclass

import numpy as np

from scale_nav.waypoint_tracking import rotate, sector_projection


@dataclass(frozen=True)
class Rule:
    radius: float = 1.75
    stop_floor: float = 1.0
    gain: float = 0.08
    angle: float = 0.65
    adaptive: bool = False
    keep_range: bool = False
    straight: bool = False


RULES = {
    "legacy": Rule(),
    "brake": Rule(stop_floor=2.15),
    "range": Rule(radius=3.0),
    "reach": Rule(3.0, 2.15),
    "hold": Rule(3.0, 2.15, 0.0),
    "fast": Rule(3.0, 2.15, 0.30),
    "slow": Rule(3.0, 2.15, 0.025),
    "align": Rule(3.0, 2.15, 0.08, 0.45, True),
    "median": Rule(3.4, 2.55),
    "fixed": Rule(3.4, 2.55, straight=True),
    "relock": Rule(3.0, 2.15, 0.08, 0.65, True, True),
}


def update(old, odom, yaw, observation, rule):
    """In the launch frame, project a candidate endpoint before the next control step."""

    def project(p):
        return sector_projection(p, radius=rule.radius, half_angle=rule.angle)

    if old is None:
        pos = np.zeros(2)
        goal = project(observation)
        launch = goal.copy()
    else:
        pos, goal, launch = old
        pos = pos + rotate(odom[:2], yaw - odom[2])
        measured = pos + rotate(observation, yaw)
        gain = rule.gain
        if rule.adaptive:
            # Ignore large jumps while turning away; restore visual corrections on alignment.
            facing = rotate(goal - pos, -yaw)
            visible = facing[0] > 1.4 * abs(facing[1])
            agreement = np.linalg.norm(measured - goal)
            gain = (0.18 if visible else 0.02) * min(1.0, 0.8 / max(agreement, 0.01))
        goal = project(goal + gain * (measured - goal))
        if rule.keep_range:
            ray = launch / np.linalg.norm(launch)
            goal += max(0.0, launch @ ray - 0.3 - goal @ ray) * ray
    if rule.straight:
        goal = np.array([rule.radius, 0.0])
    return (
        (pos, goal, launch),
        rotate(goal - pos, -yaw),
        bool(np.linalg.norm(pos) >= rule.stop_floor),
    )
