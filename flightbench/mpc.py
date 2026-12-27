"""Time-varying linear MPC on the benchmark Fast-Planner spline.

Use the bench_mpc horizon and the air.yaml quadratic weights and input limits.
Linearize the thrust/body-rate model around a known reference, in world-frame
rotation-vector error coordinates. Condense the resulting QPs offline. At each
control cycle solve for the current tracking error, then map the first body rate
and mass-normalized thrust to a Crazyflow attitude target and collective force.
"""

import time

import jax
import jax.numpy as j
import numpy as np
from jax.scipy.spatial.transform import Rotation
from scipy.spatial.transform import Rotation as NumpyRotation

from . import env, plant

N = 10
DT = 0.1
DRAG = np.array([0.5, 0.5, 0.57])
# A small world rotation has quaternion-vector error equal to half that rotation.
WEIGHTS = np.array([200, 200, 500, 5, 5, 10, 12.5, 12.5, 12.5])
MIN = np.tile([0.1, -12.0, -12.0, -5.0], N)
MAX = np.tile([30.0, 12.0, 12.0, 5.0], N)


def reference(spline):
    """Flatness feed-forward with nominal linear drag and velocity-aligned yaw."""
    t = np.arange(env.LIMIT)[:, None] + np.arange(N + 1) * (DT / plant.DT)
    idx = np.minimum(t.astype(int), env.LIMIT - 2)
    u = np.minimum(1.0, t - idx)[..., None]
    path = spline[idx] + (spline[idx + 1] - spline[idx]) * u
    v = path[..., 3:6]
    tvec = path[..., 6:9] + v * DRAG + np.array([0.0, 0.0, 9.8066])
    thrust = np.linalg.norm(tvec, axis=-1, keepdims=True)
    vertical = tvec / thrust
    yaw = np.arctan2(v[..., 1], v[..., 0])
    # Keep the last meaningful heading while stationary.
    valid = np.linalg.norm(v[..., :2], axis=-1) > 0.03
    last = np.maximum.accumulate(np.where(valid, np.arange(len(t))[:, None], 0), axis=0)
    yaw = np.take_along_axis(yaw, last, axis=0)
    yaw[0, 0] = yaw[1, 0]
    forward = np.stack([np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)], axis=-1)
    side = np.cross(vertical, forward)
    side /= np.linalg.norm(side, axis=-1, keepdims=True)
    rotation = np.stack([np.cross(side, vertical), side, vertical], axis=-1)
    relative = rotation[:, :-1].swapaxes(-1, -2) @ rotation[:, 1:]
    rate = NumpyRotation.from_matrix(relative.reshape(-1, 3, 3)).as_rotvec().reshape(-1, N, 3) / DT
    nominal = np.concatenate([thrust[:, :-1], rate], axis=-1)
    return rotation, nominal


def linearize(rotation, thrust):
    """Discretize the time-dependent linear model to fifth order in dt."""
    x, y, z = rotation[..., 2].transpose(2, 0, 1)
    zero = np.zeros_like(x)
    cross = np.stack([zero, z, -y, -z, zero, x, y, -x, zero], axis=-1).reshape(rotation.shape)
    m = np.zeros((*rotation.shape[:2], 13, 13))
    m[..., 0:3, 3:6] = np.eye(3)
    m[..., 3:6, 3:6] = -np.diag(DRAG)
    m[..., 3:6, 6:9] = thrust[..., None, None] * cross
    m[..., 3:6, 9] = rotation[..., 2]
    m[..., 6:9, 10:13] = rotation
    result = np.eye(13)
    for i in range(5, 0, -1):
        result = np.eye(13) + (DT / i) * (m @ result)
    return result[..., :9, :9], result[..., :9, 9:]


def condense(spline):
    rotation, nominal = reference(spline)
    a, b = linearize(rotation[:, :-1], nominal[..., 0])
    n = len(a)
    # Propagate x[k] = P[k] @ x0 + U[k] @ du for all ten prediction stages.
    p = np.broadcast_to(np.eye(9), (n, 9, 9))
    u = np.zeros((n, 9, 4 * N))
    h = np.broadcast_to(0.1 * np.eye(4 * N), (n, 4 * N, 4 * N)).copy()
    g = np.zeros((n, 4 * N, 9))
    for i in range(N):
        p = a[:, i] @ p
        u = a[:, i] @ u
        u[:, :, 4 * i : 4 * i + 4] += b[:, i]
        w = u.swapaxes(1, 2) * WEIGHTS
        h += w @ u
        g += w @ p
    norm = np.max(np.abs(h).sum(-1), axis=-1)[:, None, None]
    return dict(
        rotation=rotation[:, 0],
        feed=nominal.reshape(n, -1),
        gain=np.linalg.solve(h, g),
        h=h / norm,
        g=g / norm,
    )


def prepare(bank):
    t = time.monotonic()
    setups = [condense(np.asarray(s, np.float64)) for s in bank["spline"]]
    bank["mpc"] = {k: j.asarray(np.stack([s[k] for s in setups]), j.float32) for k in setups[0]}
    return time.monotonic() - t


def solve(qp, error):
    raw = qp["feed"]
    initial = raw - (qp["gain"] @ error[..., None])[..., 0]
    # For feasible unconstrained optima this is already the exact QP solution.
    gradient = (qp["g"] @ error[..., None])[..., 0]

    def project(x):
        return j.clip(x, j.asarray(MIN), j.asarray(MAX))

    def step(_, cmd):
        grad = (qp["h"] @ (cmd - raw)[..., None])[..., 0] + gradient
        return project(cmd - grad)

    return jax.lax.fori_loop(0, 12, step, project(initial))


def command(bank, model, f):
    idx = f.scene, j.minimum(f.age, env.LIMIT - 1)
    qp = {k: v[idx] for k, v in bank["mpc"].items()}
    target = bank["spline"][idx]
    rotation = Rotation.from_quat(f.body.quat)
    err_r = rotation * Rotation.from_matrix(qp["rotation"]).inv()
    error = j.column_stack(
        [f.body.pos - target[:, :3], f.body.vel - target[:, 3:6], err_r.as_rotvec()]
    )
    u = solve(qp, error)
    desired = rotation * Rotation.from_rotvec(DT * u[:, 1:4])
    return j.column_stack([desired.as_euler("xyz"), u[:, 0] * model[0]["mass"]])
