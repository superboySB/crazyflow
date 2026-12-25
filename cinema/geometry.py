"""Score recorded 50 Hz flights independently of the policy, rewards and references.

The motion tests, SPARC and cyclic similarity adapt the MIT-licensed Aerial
Cinematography project. See assets/priors/LICENSE and docs/geometry.md.
"""

from functools import lru_cache

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, Slerp

from .priors import HZ, STYLES, fit_dmp, load_motion

TAU = 2 * np.pi
SAMPLES = 256


def _sparc(speed: np.ndarray) -> float:
    if len(speed) < 4 or speed.sum() < 1e-12:
        return 0.0
    nfft = 16 * (1 << (len(speed) - 1).bit_length())
    spectrum = np.abs(np.fft.rfft(speed, n=nfft))
    spectrum /= spectrum[0]
    freq = np.fft.rfftfreq(nfft, 1 / HZ)
    end = np.flatnonzero((freq <= 10) & (spectrum >= 0.05))[-1]
    if end == 0:
        return 0.0
    return -float(np.hypot(1 / end, np.diff(spectrum[: end + 1])).sum())


def _channels(position: np.ndarray, quaternion: np.ndarray) -> np.ndarray:
    """Standardize the nine channels on a common grid before cyclic correlation."""
    t = np.arange(len(position)) / HZ
    grid = np.linspace(0, t[-1], SAMPLES)
    spline = CubicSpline(t, position)
    p = spline(grid)
    p -= p.mean(axis=0)
    p /= max(np.sqrt(np.mean(np.sum(p**2, axis=1))), 1e-12)
    v = spline(grid, 1)
    v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    r = Slerp(t, Rotation.from_quat(quaternion))(grid)
    rates = (r[:-1].inv() * r[1:]).as_rotvec() / grid[1]
    channels = np.column_stack((p, v, np.vstack((rates, rates[-1]))))
    sigma = channels.std(axis=0)
    constant = sigma <= 1e-7 * np.maximum(1, np.max(abs(channels), axis=0))
    channels = (channels - channels.mean(axis=0)) / np.maximum(sigma, 1e-12)
    channels[:, constant] = 0
    return channels


@lru_cache(maxsize=4)
def _prior(style: str) -> np.ndarray:
    demo = fit_dmp(load_motion(style))
    return _channels(demo.position, demo.quaternion)


def _similarity(style: str, shot: np.ndarray) -> float:
    a = _channels(shot[:, :3], shot[:, 3:7])
    b = _prior(style)
    active = np.any(a != 0, axis=0) | np.any(b != 0, axis=0)
    if not active.any():
        return 0.0
    product = np.fft.rfft(a, axis=0).conj() * np.fft.rfft(b, axis=0)
    corr = np.fft.irfft(product, n=SAMPLES, axis=0) / SAMPLES
    return float(np.clip(corr[:, active].mean(axis=1).max(), -1, 1))


def _winding(plane: np.ndarray) -> tuple[np.ndarray, float]:
    angle = np.unwrap(np.arctan2(plane[:, 1], plane[:, 0]))
    variation = np.sum(abs(np.diff(angle)))
    return (angle - angle[0]) / TAU, float(abs(angle[-1] - angle[0]) / max(variation, 1e-12))


def _orbit(x: np.ndarray, relative: np.ndarray, scores: dict) -> np.ndarray | None:
    planar = relative[:, :2]
    radius = np.linalg.norm(planar, axis=1)
    turns, consistency = _winding(planar)
    cv = radius.std() / max(radius.mean(), 1e-12)
    tangent = np.column_stack((-planar[:, 1], planar[:, 0])) / np.maximum(radius[:, None], 1e-8)
    ego = np.sum(x[:, 7:9] * tangent, axis=1) / np.maximum(radius, 0.2)
    ego_turns = abs(np.trapezoid(ego, dx=1 / HZ)) / TAU
    scores.update(
        turns=abs(turns[-1]),
        position_turns=abs(turns[-1]),
        consistency=consistency,
        radius_cv=cv,
        geometry=(
            np.ptp(turns) >= 1 - 1e-7
            and consistency >= 0.7
            and cv <= 0.5
            and radius.min() >= 0.2
            and ego_turns >= 0.5
        ),
    )
    # Use the first complete revolution, including any short initial reversal.
    lo = np.minimum.accumulate(turns)
    hi = np.maximum.accumulate(turns)
    complete = np.flatnonzero(hi - lo >= 1 - 1e-7)
    return x[: complete[0] + 1] if len(complete) else None


def _acrobatics(style: str, x: np.ndarray, relative: np.ndarray, scores: dict) -> None:
    pitch = style == "powerloop"
    index = 1 if pitch else 0
    r = Rotation.from_quat(x[:, 3:7]).as_matrix()
    axis_samples = r[:, :, index]
    up = r[:, :, 2]
    axis = np.linalg.eigh(axis_samples.T @ axis_samples)[1][:, -1]
    if axis @ axis_samples.sum(axis=0) < 0:
        axis *= -1
    first = up[0] - axis * (axis @ up[0])
    if np.linalg.norm(first) < 0.1:
        return
    first /= np.linalg.norm(first)
    basis = np.column_stack((first, np.cross(axis, first)))
    projected = up @ basis
    turns, _ = _winding(projected)
    rate_turns = np.trapezoid(x[:, 10 + index], dx=1 / HZ) / TAU

    # A continuous quaternion lift distinguishes a flip from retracing half a turn.
    q = x[:, 3:7] / np.linalg.norm(x[:, 3:7], axis=1, keepdims=True)
    sign = np.prod(np.where(np.sum(q[1:] * q[:-1], axis=1) < 0, -1, 1))
    returned = sign * (q[0] @ q[-1]) <= -np.cos(np.deg2rad(15))
    roll_or_pitch = (
        abs(turns[-1]) >= 0.95
        and abs(rate_turns) >= 0.85
        and rate_turns * turns[-1] > 0
        and min(up[0, 2], up[-1, 2]) > 0.7
        and up[:, 2].min() < -0.7
        and np.mean(axis_samples @ axis > 0.7) >= 0.8
        and np.mean(np.linalg.norm(projected, axis=1) > 0.2) >= 0.95
        and returned
    )
    scores.update(turns=abs(turns[-1]), minimum_up=up[:, 2].min(), recovery_up=up[-1, 2])
    if pitch:
        # Vertical path relative to the subject, in the actual flight heading.
        horizontal = np.cross(axis, [0.0, 0.0, 1.0])
        horizontal /= max(np.linalg.norm(horizontal), 1e-12)
        plane = np.column_stack((relative @ horizontal, relative[:, 2]))
    else:
        plane = x[:, :3] @ basis
        scores["forward_m"] = (x[-1, :3] - x[0, :3]) @ axis
    plane -= plane.mean(axis=0)
    # Fit the center only. A straight line with an axial roll cannot pass this test.
    design = np.column_stack((2 * plane, np.ones(len(plane))))
    circle, _, rank, _ = np.linalg.lstsq(design, np.sum(plane**2, axis=1), rcond=None)
    if rank < 3:
        return
    radial = plane - circle[:2]
    path, consistency = _winding(radial)
    diameter = np.linalg.norm(np.ptp(plane, axis=0))
    closure = np.linalg.norm(plane[-1] - plane[0]) / max(diameter, 1e-12)
    loop = (
        np.ptp(path) >= 0.9
        and consistency >= 0.7
        and closure <= 0.3
        and np.linalg.norm(radial, axis=1).min() >= 0.05
    )
    if pitch:
        shape = np.ptp(relative[:, 2]) >= 0.5
    else:
        shape = (
            scores["forward_m"] >= 0.5
            and diameter >= 0.3
            and abs(turns[-1]) > 0
            and 0.7 <= path[-1] / turns[-1] <= 1.3
        )
    scores.update(
        position_turns=abs(path[-1]),
        closure=closure,
        consistency=consistency,
        geometry=roll_or_pitch and loop and shape,
    )


def measure(style: str, x: np.ndarray, target: np.ndarray) -> dict[str, float]:
    """Measure one valid prefix including t=0. Check full-episode survival separately."""
    if style not in (*STYLES, "track"):
        raise ValueError(f"unknown style {style!r}")
    x = np.asarray(x, dtype=float)
    target = np.asarray(target, dtype=float)
    if x.ndim != 2 or x.shape[1] != 17 or target.shape != (len(x), 3):
        raise ValueError("expected Crazyflow state [T,17] and target [T,3]")
    scores = dict.fromkeys(
        (
            "geometry",
            "sparc",
            "similarity",
            "turns",
            "similarity_valid",
            "sparc_valid",
            "position_turns",
            "closure",
            "consistency",
            "radius_cv",
            "minimum_up",
            "recovery_up",
            "forward_m",
            "distance_drop_m",
            "tracking_fraction",
        ),
        0.0,
    )
    if (
        len(x) < 2
        or not np.isfinite(x).all()
        or not np.isfinite(target).all()
        or np.any(np.linalg.norm(x[:, 3:7], axis=1) < 1e-8)
    ):
        return scores
    scores["sparc"] = _sparc(np.linalg.norm(x[:, 7:10], axis=1))
    scores["sparc_valid"] = scores["sparc"] != 0
    relative = x[:, :3] - target
    distance = np.linalg.norm(relative, axis=1)
    scores["tracking_fraction"] = np.mean((distance >= 0.4) & (distance <= 2.5))
    shot = None
    if style == "track":
        scores["geometry"] = len(x) >= 2 * HZ + 1 and scores["tracking_fraction"] >= 0.9
    elif style == "orbit":
        shot = _orbit(x, relative, scores)
    elif style == "approach":
        if len(x) >= 4 * HZ + 1:
            shot = x[: 4 * HZ + 1]
            d = distance[: len(shot)]
            drop = d[0] - d[-1]
            consistency = drop / max(abs(np.diff(d)).sum(), 1e-12)
            bearing = -relative[: len(shot)] / np.maximum(d[:, None], 1e-8)
            forward = np.sum(np.diff(shot[:, :3], axis=0) * bearing[:-1])
            scores.update(
                distance_drop_m=drop,
                forward_m=forward,
                consistency=consistency,
                geometry=(
                    d[0] >= 4
                    and 0.4 <= d[-1] <= 2.5
                    and drop >= 2
                    and consistency >= 0.65
                    and forward >= 0.5
                ),
            )
    elif len(x) >= 2 * HZ + 1:
        shot = x[: 2 * HZ + 1]
        _acrobatics(style, shot, relative[: len(shot)], scores)
    if shot is not None:
        scores.update(similarity=_similarity(style, shot), similarity_valid=1.0)
    return {k: float(value) for k, value in scores.items()}
