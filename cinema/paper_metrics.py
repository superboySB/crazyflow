"""CPU episode summaries for the 50 Hz task-only tracking benchmark."""

import numpy as np
from scipy.spatial.transform import Rotation

from .viewer import HEIGHT, HFOV, VFOV, visibility

_DT = 0.02
_DRONE_RADIUS = 0.075
_SUBJECT_RADIUS = 0.22
_TAN_HALF_FOV = np.tan(np.deg2rad([HFOV, VFOV]) / 2)
_ACTION_SCALE = np.array([5.0, 4.0, 4.0, 3.0])


def _contacts(position: np.ndarray, distance: float, obs: np.ndarray) -> tuple[bool, bool, bool]:
    # gap is the minimum of three physics substeps. Only the last position is recorded.
    margin = _DRONE_RADIUS + 1e-6
    boundary = min(10 - max(abs(position[:2])), position[2], HEIGHT - position[2]) <= margin
    subject = distance <= _SUBJECT_RADIUS + margin
    obstacle = np.any(np.linalg.norm(obs[:, :2] - position[:2], axis=1) <= obs[:, 2] + margin)
    return bool(subject), bool(obstacle), bool(boundary)


def _episode(
    x: np.ndarray, u: np.ndarray, gap: np.ndarray, target: np.ndarray, obs: np.ndarray
) -> dict[str, int | float]:
    contacts = np.flatnonzero(gap <= 0)
    terminal = bool(len(contacts))
    n = int(contacts[0]) if terminal else len(gap) - 1
    states = np.asarray(x[: n + 1], dtype=np.float64)
    target = np.asarray(target[: n + 1], dtype=np.float64)
    commands = np.asarray(u[:n], dtype=np.float64)
    if not all(np.isfinite(a).all() for a in (states, target, commands, gap[: n + 1], obs)):
        raise FloatingPointError("nonfinite sample before or at termination")
    obs = np.asarray(obs[obs[:, 2] > 0], dtype=np.float64)
    rel = target - states[:, :3]
    distance = np.linalg.norm(rel, axis=1)
    subject, obstacle, boundary = False, False, False
    if terminal:
        subject, obstacle, boundary = _contacts(states[-1, :3], distance[-1], obs)
    collision = subject or obstacle
    # No control step is executed for a start-state contact. Keep it in the episode denominator.
    result = {
        "planned": len(gap) - 1,
        "valid": n,
        "complete": int(not terminal),
        "contact": int(terminal),
        "initial_contact": int(n == 0),
        "collision": int(n > 0 and collision),
        "subject_contact": int(subject),
        "obstacle_contact": int(obstacle),
        "boundary": int(boundary),
        "unclassified": int(terminal and not (collision or boundary)),
        "min_gap": float(gap[: n + 1].min()),
        "min_distance": float(distance.min()),
    }
    # The first row is the initial condition. It anchors differences but receives no step.
    frames = states[1:]
    active_distance = distance[1:]
    velocity = states[:, 7:10]
    speed = np.linalg.norm(velocity, axis=1)
    acceleration = np.linalg.norm(np.diff(velocity, axis=0), axis=1) / _DT
    delta = np.diff(commands, axis=0) / _ACTION_SCALE
    if n:
        inside, hidden = visibility(frames, target[1:], obs)
        body = Rotation.from_quat(frames[:, 3:7]).apply(rel[1:], inverse=True)
    else:
        inside = hidden = np.empty(0, dtype=bool)
        body = np.empty((0, 3))
    angle = np.rad2deg(np.arctan2(np.hypot(body[:, 1], body[:, 2]), body[:, 0]))
    angle[active_distance == 0] = 90
    front = body[:, 0] > 1e-6
    image = -body[front, 1:] / (body[front, :1] * _TAN_HALF_FOV)
    image_error = np.linalg.norm(image, axis=1)
    missed = hidden | ~inside
    failure = missed.copy()
    if n and collision:
        failure[-1] = True

    def mean(values: np.ndarray) -> float:
        return float(values.mean()) if values.size else 0.0

    standoff = np.abs(active_distance - 1.0)
    result.update(
        fov_lost=int((~inside).sum()),
        occluded=int(hidden.sum()),
        missed=int(missed.sum()),
        failure=int(failure.sum()),
        failure_sum=int((~inside).sum() + hidden.sum() + result["collision"]),
        framed=int((angle < 20).sum()),
        image_valid=len(image),
        distance=mean(active_distance),
        distance_std=float(active_distance.std()) if n else 0.0,
        standoff_mae=mean(standoff),
        excess_distance=mean(np.maximum(standoff - 1.0, 0.0)),
        frame_deg=mean(angle),
        image_error=mean(image_error),
        image_mse=mean(image_error**2),
        image_variance=float(image.var(axis=0).sum()) if len(image) else 0.0,
        mean_speed=mean(speed[1:]),
        peak_speed=float(speed.max()),
        peak_acceleration=float(acceleration.max(initial=0.0)),
        path_length=float(np.linalg.norm(np.diff(states[:, :3], axis=0), axis=1).sum()),
        delta_action=mean(delta**2),
    )
    return result


def score(
    x: np.ndarray, u: np.ndarray, gap: np.ndarray, target: np.ndarray, obs: np.ndarray
) -> dict[str, np.ndarray]:
    """Return per-episode statistics [B] without including terminal padding or initial frames.

    Time-major inputs have T+1 rows, including state zero and one unused last action.
    Use sums of event counts divided by the sum of valid for frame rates. Use the
    full number of episodes as the denominator for completion and contact rates.
    """
    x, u, gap, target, obs = map(np.asarray, (x, u, gap, target, obs))
    if gap.ndim != 2 or gap.shape[0] < 2 or gap.shape[1] == 0:
        raise ValueError("expected gap[T+1,B] with positive T and B")
    if (
        x.shape != (*gap.shape, 17)
        or u.shape != (*gap.shape, 4)
        or target.shape != (*gap.shape, 3)
        or obs.ndim != 3
        or obs.shape[0] != gap.shape[1]
        or obs.shape[2] != 3
    ):
        raise ValueError("expected x[T+1,B,17], u[T+1,B,4], target[T+1,B,3], obs[B,N,3]")
    # Per-episode vectorization bounds the largest working array on long CPU sweeps.
    rows = [
        _episode(x[:, i], u[:, i], gap[:, i], target[:, i], obs[i]) for i in range(gap.shape[1])
    ]
    return {key: np.asarray([row[key] for row in rows]) for key in rows[0]}
