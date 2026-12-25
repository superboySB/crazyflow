"""Seeded moving subjects and a causal shot planner. World up Z, body forward X."""

from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.signal import lfilter, lfilter_zi
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from . import physics as ph

STYLES = ("track", "orbit", "approach", "powerloop", "corkscrew")
ACRO = STYLES[-2:]
DT = ph.DT


class Scene(NamedTuple):
    ref: np.ndarray
    target: np.ndarray
    obstacles: np.ndarray
    initial: np.ndarray
    domain: np.ndarray


def diff(x):
    """Causal difference, zero derivative at the initial sample."""
    return np.diff(x, axis=0, prepend=x[:1]) / DT


def lowpass(x, alpha):
    b, a = [alpha], [1.0, alpha - 1]
    return lfilter(b, a, x, axis=0, zi=lfilter_zi(b, a).reshape((1,) + (1,) * (x.ndim - 1)) * x[0])[
        0
    ]


def attitude(p, yaw):
    """Flatness feed-forward using causal finite differences and linear drag."""
    v = diff(p)
    # No target-velocity measurement. Ramp up the estimates from the first two samples.
    a = diff(v)
    a[:2] = 0
    force = np.clip(lowpass(a, 0.35), -6, 6) + 0.51 * v + [0, 0, 9.81]
    thrust = np.linalg.norm(force, axis=1, keepdims=True)
    up = force / thrust
    left = np.column_stack([-np.sin(yaw), np.cos(yaw), yaw * 0])
    fwd = np.cross(left, up)
    fwd /= np.linalg.norm(fwd, axis=1, keepdims=True)
    rot = np.stack([fwd, np.cross(up, fwd), up], -1)
    q = Rotation.from_matrix(rot).as_quat()
    w = np.zeros_like(p)
    w[1:] = Rotation.from_matrix(rot[:-1].transpose(0, 2, 1) @ rot[1:]).as_rotvec() / DT
    w[:2] = 0
    w = np.clip(lowpass(w, 0.32), -3, 3)
    return np.column_stack([p, q, v, w, thrust, w])


def pillars(rng, subject, count):
    """Keep only the subject's corridor clear. The camera path has no exclusion zone."""
    tree = cKDTree(subject[:, :2])
    chosen = []
    for c in rng.uniform(-8.95, 8.95, size=(2000, 2)):
        if len(chosen) == count:
            break
        if tree.query(c)[0] < 1.55 or any(np.sum((c - o) ** 2) < 4.05 for o in chosen):
            continue
        chosen.append(c)
    if len(chosen) != count:
        raise ValueError("could not place pillars")
    return np.column_stack([np.array(chosen).reshape(-1, 2), np.ones(count)])


def tracking_radius(subject, heading, obs):
    """Shorten the boom when the predicted camera position approaches a cylinder."""
    v = lowpass(diff(subject[:, :2]), 0.27)
    direction = np.column_stack([np.cos(heading), np.sin(heading)])
    radius = np.ones(len(subject)) * 1.08
    for ahead in (0.0, 0.2, 0.4, 0.6):
        eye = subject[:, :2] + ahead * v - 1.08 * direction
        clearance = np.linalg.norm(eye[:, None] - obs[None, :, :2], axis=-1) - obs[:, 2]
        radius = np.minimum(radius, 0.415 + 0.665 * np.clip((clearance.min(1) - 0.45) / 1.65, 0, 1))
    return lowpass(lowpass(lowpass(radius, 0.113), 0.113), 0.113)


def subject_curve(rng, t, style, path, speed):
    # Start with a smooth ramp. Test paths and live poses never enter BPTT training.
    a, b = rng.uniform(-np.pi, np.pi, 2)
    s = np.maximum(t - (3.5 if style in ACRO else 0), 0.0)
    s = s - 0.8 * (1 - np.exp(-s / 0.8))
    if path == "stop":
        s = s + 0.95 * np.sin(s)
    z = 1.2 + 0.08 * np.cos(a)
    if style == "track":
        phase = s * speed / rng.uniform(5.2, 6.1)
        X, Y = rng.uniform(4.1, 5.5), rng.uniform(2.0, 3.3)
        x = X * np.sin(phase + a)
        y = Y * np.sin(phase * 1.57 + b) + 0.55 * np.sin(phase * 2.3)
    else:
        phase = s * 0.57 * speed / 4
        x = 1.2 * np.sin(phase + a)
        y = 1.1 * np.cos(1.44 * phase + b)
    if path in ("eight", "climb"):
        x = (4.4 if style == "track" else 1.6) * np.sin(phase + a)
        y = (2.0 if style == "track" else 0.95) * np.sin(2 * (phase + a))
    if path == "line":
        y = x * 0.2
    dz = 0.39 * np.sin(1.18 * phase) if path == "climb" else 0.0
    angle = rng.uniform(-np.pi, np.pi)
    return np.column_stack(
        [
            x * np.cos(angle) - y * np.sin(angle),
            x * np.sin(angle) + y * np.cos(angle),
            x * 0 + z + dz,
        ]
    )


def scene(rng, style, steps, count, bank, stress, path, speed, avoid=True, training=False):
    t = np.arange(steps + 1) * DT
    target = subject_curve(rng, t, style, path, speed)
    obs = pillars(rng, target, count)
    angle = rng.uniform(-np.pi, np.pi)
    yaw = np.full_like(t, angle)
    if style in ACRO:
        if steps < 100:
            raise ValueError("acrobatics require at least two seconds")
        idx = (rng.choice([0, 1, 3, 4]) if training else rng.choice([2, 5])) + 6 * (
            style == "corkscrew"
        )
        x = bank[0][:, idx].copy()
        u = bank[1][:, idx]
        yawrot = Rotation.from_euler("z", angle)
        x[:, :3] = yawrot.apply(x[:, :3])
        x[:, 7:10] = yawrot.apply(x[:, 7:10])
        x[:, 3:7] = (yawrot * Rotation.from_quat(x[:, 3:7])).as_quat()
        s = np.maximum(t - 2.0, 0)
        # Ease out of the loop along the terminal velocity and settle behind the subject.
        drift = (1.0 - np.exp(-2 * s))[:, None] * x[-1, 7:10] / 2
        end = target[0] - yawrot.apply([1.55, 0, 0.32])
        start = end - x[-1, :3] - x[-1, 7:10] / 2
        x[:, :3] += start
        pos = target - target[0] + x[-1, :3] + drift
        pos[:101] = x[:, :3]
        # Face the subject as the axial drift ends.
        heading = np.unwrap(np.arctan2(*(target - pos)[:, [1, 0]].T))
        ref = attitude(pos, heading)
        ref[:100] = np.column_stack([x[:-1, :13], u])
        ref[100, :13] = x[-1, :13]
    else:
        radius = np.ones_like(t) * 1.08
        if style == "orbit":
            radius *= rng.uniform(1.35, 1.8)
            yaw += t * rng.choice([-1, 1]) * rng.uniform(0.83, 1.19)
        if style == "approach":
            h = np.minimum(t / rng.uniform(3.6, 4.4), 1.0)
            radius += rng.uniform(4.15, 5.35) * (1 - h**3 * (10 - 15 * h + 6 * h * h))
            yaw += 0.13 * np.sin(0.9 * t)
        if count and avoid:
            radius = tracking_radius(target, yaw, obs)
        pos = target - np.column_stack([radius * np.cos(yaw), radius * np.sin(yaw), t * 0 - 0.035])
        ref = attitude(pos, yaw)
    initial = np.r_[ref[0, :13], np.full(4, float(ph.rpm(ph.MASS * 9.81 / 4)))]
    initial[:3] += stress * rng.uniform(-0.105, 0.105, 3)
    initial[3:7] = (
        Rotation.from_quat(initial[3:7])
        * Rotation.from_rotvec(stress * rng.uniform(-0.075, 0.075, 3))
    ).as_quat()
    initial[7:10] += stress * rng.uniform(-0.16, 0.16, 3)
    initial[10:13] += stress * rng.uniform(-0.17, 0.17, 3)
    domain = np.array([1.0, 0.0, 0.0, 0.0]) + stress * rng.uniform(-1, 1, 4) * [
        0.035,
        0.21,
        0.21,
        0.13,
    ]
    return Scene(ref, target, obs, initial, domain)


def batch(
    style,
    seed,
    episodes,
    seconds,
    *,
    count=0,
    stress=1.0,
    path="random",
    speed=4.0,
    avoid=True,
    loops=Path("assets/models/loops.npz"),
    training=False,
    offset=0,
):
    if count and style != "track":
        raise ValueError("pillars are defined for the track benchmark")
    if style not in STYLES or count not in (0, 5, 10, 15, 20) or episodes < 1 or seconds <= 0:
        raise ValueError("invalid scenario")
    with np.load(loops) as data:
        bank = data["x"], data["u"]
    scenes = [
        scene(
            np.random.default_rng([seed, i, STYLES.index(style)]),
            style,
            round(seconds / DT),
            count,
            bank,
            stress,
            path,
            speed,
            avoid,
            training,
        )
        for i in range(offset, offset + episodes)
    ]
    return Scene(*(np.stack(v, axis=int(i < 2)).astype("f") for i, v in enumerate(zip(*scenes))))
