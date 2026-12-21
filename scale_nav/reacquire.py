"""React to an interrupted approach using odometry and the last guarded command."""

from dataclasses import dataclass

import numpy as np

from scale_nav.waypoint_tracking import rotate, sector_projection, track


@dataclass(frozen=True)
class Recovery:
    correct: bool = True
    sidestep: bool = False
    release: bool = False
    shadow: bool = False
    separate_range: bool = False


MODES = {
    "event": Recovery(correct=False),
    "refresh": Recovery(),
    "slide": Recovery(sidestep=True),
    "slideonly": Recovery(correct=False, sidestep=True),
    "bearing": Recovery(sidestep=True, separate_range=True),
    "bearingfree": Recovery(sidestep=True, release=True, separate_range=True),
    "release": Recovery(sidestep=True, release=True),
    "handoff": Recovery(sidestep=True, release=True, shadow=True),
}


@dataclass
class Estimate:
    position: np.ndarray
    goal: np.ndarray
    base: np.ndarray
    active: bool = False
    free: int = 0
    stalled: int = 0
    bypass: np.ndarray | None = None
    countdown: int = 0
    shadow: np.ndarray | None = None
    released: bool = False


def range_blend(prior, observed, gain):
    """Update bearing quickly while retaining the slow 8% update on remaining range."""
    direction = prior + gain * (observed - prior)
    norm = np.linalg.norm(direction)
    distance = 0.92 * np.linalg.norm(prior) + 0.08 * np.linalg.norm(observed)
    if norm < 1e-8:
        return prior
    return direction * (distance / norm)


def observe(old, odometry, yaw, raw, rule, previous, ranges):
    """Track the language goal in the launch frame, retaining no trajectory or map."""
    if old is None:
        pos = np.zeros(2)
        goal = sector_projection(raw)
        active = False
        shadow = goal.copy()
        released = False
        free = stalled = countdown = 0
        bypass = None
    else:
        moved = rotate(odometry[:2], yaw - odometry[2])
        pos = old.position + moved
        prev_goal = old.goal - old.position
        dist = np.linalg.norm(prev_goal)
        blocked = np.linalg.norm(previous[:2] - old.base[:2]) > 0.01
        active = old.active or (blocked and np.linalg.norm(old.position) < 1.75)
        free = 0 if blocked else old.free + 1
        progress = prev_goal @ moved / max(dist, 0.01)
        stalled = max(0, old.stalled + (1 if blocked and progress < 0.045 else -2))
        observed = pos + rotate(raw, yaw)
        gain = 0.08
        if active and rule.correct:
            # During diversion, prefer propagation. Reacquire with a fresh view
            # once the heading has returned to the estimated target.
            target = rotate(old.goal - pos, -yaw)
            frontal = target[0] > 1.5 * abs(target[1])
            gain = 0.30 if free >= 2 and frontal else 0.025
        goal = old.goal + gain * (observed - old.goal)
        if active and rule.separate_range and free >= 2 and gain > 0.08:
            goal = pos + range_blend(old.goal - pos, observed - pos, gain)
        # An independent estimate never inherits the outward shift during the detour.
        shadow = sector_projection(old.shadow + 0.08 * (observed - old.shadow))
        released = old.released
        if rule.release and active and not released and old.countdown <= 0:
            frontal = rotate(old.goal - pos, -yaw)
            if free >= 2 and np.linalg.norm(pos) >= 1.60 and frontal[0] > 0.9 * abs(frontal[1]):
                released = True
                if rule.shadow:
                    goal = shadow.copy()

        countdown = old.countdown - 1
        bypass = old.bypass
        if rule.sidestep and stalled >= 6 and countdown <= 0 and dist > 0.85:
            # Choose the freer flank and hold its local subgoal for at most 2 s.
            right, left = np.median(ranges[[1, 3], 3:5], axis=(1, 2))
            side = 1.0 if right >= left else -1.0
            bypass = pos + rotate(np.array([0.22, 0.95 * side]), yaw)
            countdown = 8
            stalled = 0
    goal = sector_projection(goal, radius=3.4 if active and not released else 1.75)
    point = rotate(goal - pos, -yaw)
    detouring = countdown > 0 and np.linalg.norm(bypass - pos) > 0.25
    aim = rotate(bypass - pos, -yaw) if detouring else point
    memory = Estimate(
        pos,
        goal,
        track(aim),
        active,
        free,
        stalled,
        bypass,
        countdown if detouring else 0,
        shadow,
        released,
    )
    floor = 2.55 if active else 1.0
    return memory, point, aim, bool(not detouring and np.linalg.norm(pos) >= floor)
