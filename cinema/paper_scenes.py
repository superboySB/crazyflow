"""Reproducible 50 Hz planar Ruckig subjects and Halton cylinder maps."""

import math
from functools import lru_cache

import numpy as np
from ruckig import InputParameter, Result, Ruckig, RuckigError, Trajectory
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from . import physics as ph
from .scenes import Scene

DT = ph.DT
ACCELERATION = 8.0
JERK = 20.0
SAFE_BOX = 9.5
RADIUS = 1.0
DENSITIES = (0, 5, 10, 15, 20)


def _braking_speed(distance: float) -> float:
    """Largest v with zero initial acceleration that can stop inside distance."""
    a, j = ACCELERATION / math.sqrt(2), JERK / math.sqrt(2)
    if distance <= a**3 / j**2:
        return (distance**2 * j) ** (1 / 3)
    b = a**2 / (2 * j)
    return math.sqrt(b**2 + 2 * a * distance) - b


def _velocity(x: float, y: float, dx: float, dy: float, speed: float, fraction: float):
    """Maintain heading while respecting each axis' speed and stopping distance."""
    scalar = fraction * speed
    for pos, direction in ((x, dx), (y, dy)):
        if direction:
            distance = SAFE_BOX - math.copysign(1.0, direction) * pos - 0.15
            limit = min(speed / math.sqrt(2), _braking_speed(distance))
            scalar = min(scalar, limit * 0.999 / abs(direction))
    return [scalar * dx, scalar * dy]


def _subject(rng: np.random.Generator, steps: int, speed: float) -> np.ndarray:
    """Join continuous-time state-to-state primitives on a single control clock."""
    x, y = rng.uniform(-8.0, 8.0, 2).tolist()
    while True:
        angle = rng.uniform(-math.pi, math.pi)
        dx, dy = math.cos(angle), math.sin(angle)
        if max(abs(x + 2 * dx), abs(y + 2 * dy)) < 9.0:
            break
    velocity = _velocity(x, y, dx, dy, speed, rng.uniform(0.1, 0.3))
    planner, request, curve = Ruckig(2), InputParameter(2), Trajectory(2)
    request.max_velocity = [speed / math.sqrt(2)] * 2
    request.current_acceleration = request.target_acceleration = [0.0, 0.0]
    positions = np.empty((steps + 1, 3))
    positions[:, 2] = 1.2
    positions[0, :2] = x, y
    start, index = 0.0, 1
    while index <= steps:
        request.current_position = [x, y]
        request.current_velocity = velocity
        for _ in range(256):
            theta = rng.uniform(-math.pi, math.pi)
            dx, dy = math.cos(theta), math.sin(theta)
            distance = rng.uniform(3.0, 11.0)
            gx, gy = x + distance * dx, y + distance * dy
            if max(abs(gx), abs(gy)) > 9.0:
                continue
            goal_velocity = _velocity(gx, gy, dx, dy, speed, rng.uniform(0.2, 0.85))
            request.target_position = [gx, gy]
            request.target_velocity = goal_velocity
            accepted = False
            for retry in range(3):
                request.max_acceleration = [(ACCELERATION + retry) / math.sqrt(2)] * 2
                request.max_jerk = [(JERK + 2 * retry) / math.sqrt(2)] * 2
                try:
                    status = planner.calculate(request, curve)
                except RuckigError:
                    break
                if status not in (Result.Working, Result.Finished) or curve.duration <= 0:
                    break
                end = start + curve.duration
                # Bound between all grid samples within this episode.
                # At any intermediate time the nearest sample or endpoint is <= dt/2 away.
                stop = min(steps + 1, math.floor(end / DT) + 1)
                samples = np.array([curve.at_time(i * DT - start)[0] for i in range(index, stop)])
                if np.max(np.abs(samples)) + speed * DT / 2 > SAFE_BOX:
                    continue
                positions[index:stop, :2] = samples
                start, index = end, stop
                accepted = True
                x, y, velocity = gx, gy, goal_velocity
                break
            if accepted:
                break
        else:
            raise RuntimeError("No feasible bounded Ruckig segment after 256 attempts")
    return positions


@lru_cache(maxsize=1)
def _halton() -> np.ndarray:
    """One low-discrepancy base-2/base-3 sequence, shifted independently per world."""
    return qmc.Halton(2, scramble=False).random(4096)


def _map(rng, target, drone, speed):
    """Exclude the subject path and the initial sight line, never the aircraft path."""
    lo = drone[:2]
    ray = target[0, :2] - lo
    tree = cKDTree(target[:, :2])
    minimum = RADIUS + 0.25 + speed * DT / 2
    shift = rng.random(2)
    keep = np.empty((max(DENSITIES), 3))
    keep[:, 2] = RADIUS
    n = 0
    for chunk in np.split(_halton(), 32):
        centers = ((chunk + shift) % 1 - 0.5) * 18.0
        clear = np.isinf(tree.query(centers, distance_upper_bound=minimum)[0])
        delta = centers - lo
        along = np.clip((delta @ ray) / (ray @ ray), 0, 1)
        clear &= np.linalg.norm(delta - along[:, None] * ray, axis=1) > RADIUS + 0.15
        for c in centers[clear]:
            if n and np.any(np.sum((keep[:n, :2] - c) ** 2, axis=1) < 4.01):
                continue
            keep[n, :2] = c
            n += 1
            if n == len(keep):
                return keep
    return None


def _spawn(rng, first, stress, rpm):
    """Point toward the initial subject measurement without using future velocity."""
    while True:
        yaw = rng.uniform(-math.pi, math.pi)
        distance = rng.uniform(1.5, 1.9)
        p = first - distance * np.array([math.cos(yaw), math.sin(yaw), 0.0])
        if np.max(np.abs(p[:2])) <= 9.5:
            break
    p[2] += stress * rng.uniform(-0.075, 0.075)
    tilt = rng.uniform(-1.0, 1.0, 3) * [0.04 * stress, 0.04 * stress, 0.15]
    quat = Rotation.from_euler("xyz", tilt + [0.0, 0.0, yaw]).as_quat()
    velocity = rng.uniform(-1.0, 1.0, 6) * stress * [0.16, 0.16, 0.16, 0.17, 0.17, 0.17]
    initial = np.concatenate([p, quat, velocity, np.full(4, rpm)])
    domain = np.array([1.0, 0.0, 0.0, 0.0]) + stress * rng.uniform(-1.0, 1.0, 4) * [
        0.035,
        0.21,
        0.21,
        0.13,
    ]
    return initial, domain


def batch(seed, episodes, seconds, count=10, speed=4.0, stress=1.0, offset=0):
    """Make a batch indexed by absolute episode ID, independent of batch partitioning."""
    if not all(isinstance(i, (int, np.integer)) for i in (seed, episodes, offset, count)):
        raise ValueError("Use integers for seed, episodes, offset and count")
    if min(seed, offset) < 0 or episodes <= 0 or count not in DENSITIES:
        raise ValueError("Invalid episode range or obstacle count")
    if not np.isfinite([seconds, speed, stress]).all() or not (
        0 < speed <= 12 and 0 <= stress <= 4
    ):
        raise ValueError("Require finite duration, 0 < speed <= 12 and 0 <= stress <= 4")
    steps = round(seconds / DT)
    if steps < 1 or not math.isclose(steps * DT, seconds):
        raise ValueError("Duration must be a positive multiple of 20 ms")
    targets = np.empty((steps + 1, episodes, 3), dtype=np.float32)
    obstacles = np.empty((episodes, count, 3), dtype=np.float32)
    initial = np.empty((episodes, 17), dtype=np.float32)
    domain = np.empty((episodes, 4), dtype=np.float32)
    rpm = float(ph.rpm(ph.MASS * 9.81 / 4))
    for i in range(episodes):
        for attempt in range(128):
            streams = np.random.SeedSequence([seed, offset + i, attempt]).spawn(3)
            path_rng, init_rng, map_rng = map(np.random.default_rng, streams)
            target = _subject(path_rng, steps, speed)
            x, d = _spawn(init_rng, target[0], stress, rpm)
            pillars = _map(map_rng, target, x, speed)
            if pillars is not None:
                targets[:, i], obstacles[i], initial[i], domain[i] = target, pillars[:count], x, d
                break
        else:
            raise RuntimeError(f"Failed to place 20 pillars for seed={seed}, episode={offset + i}")
    return Scene(None, targets, obstacles, initial, domain)


def surge_batch(seed, episodes, count, pace):
    """Accelerating transfer curriculum, distinct from the Ruckig protocol."""
    from . import scenes

    return scenes.batch(
        "track",
        seed,
        episodes,
        30,
        count=count,
        speed=pace,
        path="stop",
        stress=1.5,
        training=True,
        avoid=True,
    )._replace(ref=None)
