"""50 Hz CTBR interface to the Crazyflow first-principles rotor model."""

import os
import tomllib
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.spatial.transform import Rotation

from crazyflow.dynamics import load_fn_params
from crazyflow.dynamics.first_principles import dynamics
from crazyflow.paths import resource_path

DT = 0.02
TICKS = 3
H = DT / TICKS
P = {k: jnp.asarray(v, jnp.float32) for k, v in load_fn_params(dynamics, "cf21B_500").items()}
MASS = float(P["mass"])
K0, K1, K2 = P["rpm2thrust"].reshape(3)
MIX = np.asarray(P["mixing_matrix"])
ARM = float(P["L"])
KT = float(P["rpm2torque"].reshape(3)[2])
ALLOC = jnp.asarray(
    np.linalg.inv(np.vstack((np.ones(4), MIX[:2] * ARM, MIX[2] * KT / float(K2)))), jnp.float32
)
PARAM_FILE = Path(
    os.environ.get("CRAZYFLOW_PARAMS")
    or resource_path("config/dynamics/first_principles/params.toml")
)
with PARAM_FILE.open("rb") as f:
    vehicle = tomllib.load(f)["cf21B_500"]
MIN_N, MAX_N = vehicle["thrust_min"], vehicle["thrust_max"]
LOW = jnp.array([4 * MIN_N / MASS, -12.0, -12.0, -6.0])
HIGH = jnp.array([4 * MAX_N / MASS, 12.0, 12.0, 6.0])
HOVER = jnp.array([9.81, 0.0, 0.0, 0.0])


def rotation(x):
    return Rotation.from_quat(x[..., 3:7]).as_matrix()


def rpm(thrust):
    return (-K1 + jnp.sqrt(jnp.maximum(K1**2 + 4 * K2 * (thrust - K0), 1e-18))) / (2 * K2)


def integrate(q, dr):
    angle = jnp.sqrt(jnp.maximum(jnp.sum(dr**2, -1, keepdims=True), 1e-12))
    v, s = dr * (jnp.sin(0.5 * angle) / angle), jnp.cos(0.5 * angle)
    a, b = q[..., :3], q[..., 3:4]
    raw = jnp.concatenate(
        (a * s + b * v + jnp.cross(a, v), b * s - jnp.sum(a * v, -1, keepdims=True)), -1
    )
    return raw / jnp.linalg.norm(raw, axis=-1, keepdims=True)


def controller(x, u):
    """Damp the measured rotor torque in the body-rate loop, then desaturate."""
    w, m = x[:, 10:13], x[:, 13:]
    f = K0 + m * (K1 + K2 * m)
    open_loop = (f @ P["mixing_matrix"].T) * jnp.array([ARM, ARM, 0.0])
    alpha = (u[:, 1:] - w) * jnp.array([39.0, 39.0, 19.0])
    torque = alpha @ P["J"].T + jnp.cross(w, w @ P["J"].T) - 1.15 * open_loop
    delta = torque @ ALLOC[:, 1:].T
    # Give attitude control up to 12% collective headroom at the limits.
    base = u[:, :1] * MASS / 4
    cap = 0.12 * (MAX_N - MIN_N)
    base = jnp.clip(
        base,
        MIN_N + jnp.minimum(-delta.min(-1, keepdims=True), cap),
        MAX_N - jnp.minimum(delta.max(-1, keepdims=True), cap),
    )
    room = jnp.where(delta > 0, MAX_N - base, base - MIN_N)
    scale = (jnp.abs(delta) / jnp.maximum(room, 1e-6)).max(-1, keepdims=True)
    return rpm(jnp.clip(base + delta / jnp.maximum(1.0, scale), MIN_N, MAX_N))


def tick(x, u, domain):
    # Domain [relative thrust effectiveness, wind acceleration x/y/z].
    motors = x[:, 13:]
    total = (K0 + motors * (K1 + K2 * motors)).sum(-1, keepdims=True)
    force = domain[:, 1:] * MASS + rotation(x)[:, :, 2] * ((domain[:, :1] - 1) * total)
    _, _, acc, alpha, drpm = dynamics(
        x[:, :3], x[:, 3:7], x[:, 7:10], x[:, 10:13], controller(x, u), motors, dist_f=force, **P
    )
    v = x[:, 7:10] + H * acc
    w = x[:, 10:13] + H * alpha
    return jnp.concatenate(
        [x[:, :3] + H * v, integrate(x[:, 3:7], H * w), v, w, motors + H * drpm], -1
    )


def step(x, u, domain):
    """Each decision is held for three 150 Hz physical ticks."""

    def body(state, _):
        y = tick(state, u, domain)
        return y, y

    return jax.lax.scan(body, x, None, length=TICKS)
