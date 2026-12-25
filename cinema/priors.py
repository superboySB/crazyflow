"""Prepare 50 Hz AMP transitions from video poses or procedural acrobatics.

The DMP and transition conventions follow the MIT-licensed Aerial Cinematography
reproduction project. See assets/priors/LICENSE and docs/priors.md for provenance.
"""

import argparse
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation

from crazyflow.paths import resource_path

STYLES = ("orbit", "approach", "powerloop", "corkscrew")
HZ = 50
BASES = 3000


class Motion(NamedTuple):
    """Time in seconds, world position, body-to-world xyzw, world subject and source."""

    time: np.ndarray
    position: np.ndarray
    quaternion: np.ndarray
    subject_position: np.ndarray
    metadata: dict


def _continuous(q: np.ndarray) -> np.ndarray:
    lengths = np.linalg.norm(q, axis=1, keepdims=True)
    if not np.isfinite(lengths).all() or np.any(lengths < 1e-8):
        raise ValueError("invalid quaternion norm")
    q = q / lengths
    # A complete turn ends on the opposite sheet of the quaternion double cover.
    signs = np.where(np.sum(q[1:] * q[:-1], axis=1) < 0, -1, 1)
    q[1:] *= np.cumprod(signs)[:, None]
    return q


def _video(style: str) -> Motion:
    with np.load(resource_path(f"assets/priors/{style}.npz"), allow_pickle=False) as data:
        camera = data["camera_from_world"].astype(float)
        world = Rotation.from_quat(data["world_rotation_xyzw"]).as_matrix()
        inv = camera[:, :, :3].transpose(0, 2, 1)
        center = -(inv @ camera[:, :, 3:])[..., 0]
        offset = (center - data["static_focus"]) @ world.T * data["scale"]
        # Columns are forward, left, up in OpenCV camera coordinates.
        camera_from_body = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]])
        rotation = Rotation.from_matrix(world @ inv @ camera_from_body)
        subject = np.broadcast_to(data["subject_anchor"], offset.shape)
        metadata = json.loads(data["meta_json"].item())
        return Motion(data["time"], offset + subject, rotation.as_quat(), subject, metadata)


def _acrobatics(style: str) -> Motion:
    # Geometric demonstrations only. The simulation must independently execute the turn.
    t = np.arange(101) / HZ
    phase = np.pi * t
    forward = np.column_stack((t, np.zeros_like(t), np.full_like(t, 2.0)))
    z = -0.65 * np.cos(phase)
    lateral = 0.65 * np.sin(phase)
    if style == "powerloop":
        offset = np.column_stack((lateral, np.zeros_like(t), z))
        rotation = Rotation.from_euler("y", -phase[:, None])
    else:
        offset = np.column_stack((np.zeros_like(t), lateral, z))
        rotation = Rotation.from_euler("x", phase[:, None])
    meta = dict(style=style, provenance="synthetic_geometry", metric_scale=True, author_data=False)
    return Motion(t, forward + offset, rotation.as_quat(), forward + [1.5, 0, 0], meta)


def load_motion(style: str, source: Path | str | None = None) -> Motion:
    """Load one labelled motion, rejecting poses with no independently supplied subject."""
    if style not in STYLES:
        raise ValueError(f"unknown style {style!r}")
    if source is None:
        motion = _video(style) if style in ("orbit", "approach") else _acrobatics(style)
    else:
        with np.load(source, allow_pickle=False) as data:
            keys = ("time", "position", "quaternion", "subject_position", "meta_json")
            missing = set(keys) - set(data.files)
            if missing:
                raise ValueError(f"missing motion fields: {sorted(missing)}")
            motion = Motion(
                *(np.asarray(data[k], dtype=float) for k in keys[:-1]),
                json.loads(data["meta_json"].item()),
            )
    t, p, q, subject, meta = motion
    if t.ndim != 1 or len(t) < 5 or not np.all(np.diff(t) > 0):
        raise ValueError("time must be strictly increasing [N], N >= 5")
    if p.shape != (len(t), 3) or q.shape != (len(t), 4) or subject.shape != p.shape:
        raise ValueError("expected position[N,3], quaternion[N,4], subject_position[N,3]")
    if not all(np.isfinite(x).all() for x in motion[:-1]):
        raise ValueError("nonfinite samples")
    if not isinstance(meta, dict) or meta.get("style") != style or not meta.get("provenance"):
        raise ValueError("meta_json must declare matching style and provenance")
    return Motion(t - t[0], p, _continuous(q), subject, meta)


def fit_dmp(motion: Motion, temporal_scale: float = 1.0, spatial_scale: float = 1.0) -> Motion:
    """Fit and integrate seven channels in dimensionless time, sampling at 50 Hz."""
    if not all(np.isfinite(x) and x > 0 for x in (temporal_scale, spatial_scale)):
        raise ValueError("time and spatial scales must be positive and finite")
    t, p, q, subject, meta = motion
    duration = t[-1]
    horizon = duration * temporal_scale
    steps = int(np.floor(horizon * HZ + 1e-8))
    if steps < 2:
        raise ValueError("scaled clip needs at least three samples at 50 Hz")
    count = max(5, int(np.ceil(duration * HZ)) + 1)
    u = np.linspace(0, 1, count)
    y = CubicSpline(t / duration, np.column_stack((p, q)))(u)
    y = savgol_filter(y, min(11, (count - 1) // 2 * 2 + 1), 3, axis=0)
    y[:, 3:] = _continuous(y[:, 3:])
    dy = np.gradient(y, u, axis=0, edge_order=2)
    ddy = np.gradient(dy, u, axis=0, edge_order=2)
    goal = y[-1]
    amplitude = np.where(abs(goal - y[0]) > 1e-3, goal - y[0], np.ptp(y, axis=0))
    amplitude = np.where(abs(amplitude) < 1e-8, 1.0, amplitude)

    centers = np.exp(-np.linspace(0, 1, BASES))
    widths = np.maximum(abs(np.gradient(centers)), 2 / (count - 1))

    def basis(time: np.ndarray) -> np.ndarray:
        phase = np.exp(-time[:, None])
        weights = np.exp(-(((phase - centers) / widths) ** 2))
        return weights * (phase / weights.sum(axis=1, keepdims=True))

    design = basis(u)
    gram = design @ design.T
    gram.flat[:: count + 1] += 1e-5 * np.trace(gram) / count
    target = (ddy - 4 * (goal - y - dy)) / amplitude
    coefficients = design.T @ np.linalg.solve(gram, target)

    # Resolve the forcing at RK4 half-steps even for time-compressed clips.
    ticks = max(1, int(np.ceil(2 * count / steps)))
    h = 1 / (HZ * horizon * ticks)
    grid = np.arange(steps * ticks * 2 + 1) * (h / 2)
    forcing = np.concatenate(
        [basis(g) @ coefficients for g in np.array_split(grid, 1 + len(grid) // 256)]
    )
    forcing *= amplitude
    state = np.stack((y[0], dy[0]))

    def rhs(x: np.ndarray, f: np.ndarray) -> np.ndarray:
        return np.stack((x[1], 4 * (goal - x[0] - x[1]) + f))

    samples = [y[0]]
    for i in range(steps * ticks):
        f0, fm, f1 = forcing[2 * i : 2 * i + 3]
        k1 = rhs(state, f0)
        k2 = rhs(state + h / 2 * k1, fm)
        k3 = rhs(state + h / 2 * k2, fm)
        k4 = rhs(state + h * k3, f1)
        state = state + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        if (i + 1) % ticks == 0:
            samples.append(state[0])
    out = np.array(samples)
    time = np.arange(steps + 1) / HZ
    focus = CubicSpline(t, subject)(time / temporal_scale)
    metadata = {
        **meta,
        "dmp": dict(bases=BASES, hz=HZ, temporal_scale=temporal_scale, spatial_scale=spatial_scale),
    }
    return Motion(
        time,
        p[0] + (out[:, :3] - p[0]) * spatial_scale,
        _continuous(out[:, 3:]),
        p[0] + (focus - p[0]) * spatial_scale,
        metadata,
    )


def transitions(motion: Motion, yaw_copies: int = 8) -> np.ndarray:
    """Stack adjacent 24D features within each yaw augmentation, never across clips."""
    if yaw_copies < 1:
        raise ValueError("yaw_copies must be positive")
    t, p, q, subject, _ = motion
    if len(t) < 3 or not np.allclose(np.diff(t), 1 / HZ):
        raise ValueError("AMP transitions require at least three 50 Hz samples")
    rot = Rotation.from_quat(q)
    velocity = np.gradient(p, t, axis=0, edge_order=2)
    body_velocity = rot.inv().apply(velocity)
    # Same-timestamp SO(3) derivative on a uniform grid. Use one-sided endpoint stencils.
    increments = (rot[:-1].inv() * rot[1:]).as_rotvec()
    omega = np.empty_like(p)
    omega[1:-1] = 0.5 * (increments[1:] + increments[:-1])
    omega[0] = 2 * increments[0] - 0.5 * (rot[0].inv() * rot[2]).as_rotvec()
    omega[-1] = 2 * increments[-1] + 0.5 * (rot[-1].inv() * rot[-3]).as_rotvec()
    omega *= HZ
    indices = np.maximum(0, np.arange(len(t))[:, None] - np.arange(4))
    pairs = []
    for yaw in np.arange(yaw_copies) * (2 * np.pi / yaw_copies):
        change = Rotation.from_euler("z", yaw)
        orientation = (change * rot).as_matrix()[:, :2].reshape(-1, 6)
        history = change.apply(subject - p)[indices].reshape(-1, 12)
        frame = np.column_stack((orientation, body_velocity, omega, history))
        pairs.append(np.column_stack((frame[:-1], frame[1:])))
    result = np.concatenate(pairs).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite AMP features")
    return result


def expert_pairs(
    style: str,
    source: Path | str | None = None,
    *,
    temporal_scale: float = 1.0,
    spatial_scale: float = 1.0,
    yaw_copies: int = 8,
) -> np.ndarray:
    """Return raw float32 [N,48] AMP expert transitions for one style."""
    motion = fit_dmp(load_motion(style, source), temporal_scale, spatial_scale)
    return transitions(motion, yaw_copies)


def main() -> None:
    """Export the base 50 Hz trajectory and all augmented transitions as NPZ."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/priors"))
    parser.add_argument("--style", choices=STYLES)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--temporal-scale", type=float, default=1.0)
    parser.add_argument("--spatial-scale", type=float, default=1.0)
    parser.add_argument("--yaw-copies", type=int, default=8)
    args = parser.parse_args()
    if args.source and not args.style:
        parser.error("--source requires --style")
    args.output.mkdir(parents=True, exist_ok=True)
    for style in (args.style,) if args.style else STYLES:
        path = args.output / f"{style}.npz"
        if args.source and path.resolve() == args.source.resolve():
            parser.error("choose a different output directory to preserve the source")
        if path.resolve().parent == resource_path("assets/priors").resolve():
            parser.error("choose an output directory outside the bundled camera inputs")
        motion = fit_dmp(load_motion(style, args.source), args.temporal_scale, args.spatial_scale)
        pairs = transitions(motion, args.yaw_copies)
        np.savez_compressed(
            path,
            time=motion.time,
            position=motion.position,
            quaternion=motion.quaternion,
            subject_position=motion.subject_position,
            pairs=pairs,
            meta_json=json.dumps({**motion.metadata, "yaw_copies": args.yaw_copies}),
        )
        description = motion.metadata["provenance"]
        print(f"{path}: {len(motion.time)} frames, {len(pairs)} pairs, {description}")


if __name__ == "__main__":
    main()
