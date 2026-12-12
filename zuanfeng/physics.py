"""Crazyflow free flight, with a shared angular velocity loop and mixer."""

import math

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.spatial.transform import Rotation

from crazyflow.dynamics import load_fn_params
from crazyflow.dynamics.first_principles import dynamics

DT = 0.04
TICKS = 6
H = DT / TICKS
STEPS = 32
DELAY = 4
OMEGA_MAX = 24000 * math.pi / 30
MAX_THRUST = 1.358 * (9.96063125e-8 * OMEGA_MAX**2 - 2.55003087e-5 * OMEGA_MAX + 5.84422691e-3)
P = {k: jnp.asarray(v, jnp.float32) for k, v in load_fn_params(dynamics, "cf21B_500").items()}
MASS = float(P["mass"].item())
HOVER = MASS * 9.81 / MAX_THRUST
NEUTRAL = jnp.array([0.0, 0.0, 0.0, HOVER])
K0, K1, K2 = P["rpm2thrust"].reshape(-1, 3)[0]
MIXER = np.asarray(P["mixing_matrix"])
ARM = float(P["L"].item())
KT = float(P["rpm2torque"].reshape(-1, 3)[0, 2])
ALLOC = jnp.asarray(
    np.linalg.inv(np.vstack((np.ones(4), MIXER[:2] * ARM, MIXER[2] * KT / float(K2)))), jnp.float32
)


def rotation(x: jax.Array) -> jax.Array:
    """Return body-to-world rotation matrices from the scalar-last state quaternions."""
    return Rotation.from_quat(x[..., 3:7]).as_matrix()


def angles(x: jax.Array) -> jax.Array:
    """Extract roll and pitch in radians along the last axis."""
    r = rotation(x)
    return jnp.stack(
        [
            jnp.arctan2(r[..., 2, 1], r[..., 2, 2]),
            jnp.arcsin(jnp.clip(-r[..., 2, 0], -0.999999, 0.999999)),
        ],
        -1,
    )


def rpm(thrust: float | jax.Array) -> jax.Array:
    """Invert the per-motor thrust curve in newtons, returning zero RPM for idle motors."""
    speed = (-K1 + jnp.sqrt(jnp.maximum(K1**2 + 4 * K2 * (thrust - K0), 1e-18))) / (2 * K2)
    return jnp.where(thrust > 0, speed, 0.0)


def controller(x: jax.Array, u: jax.Array, ratio: jax.Array, *, rate: bool = False) -> jax.Array:
    """Run the shared rate loop and mixer, optionally bypassing the outer attitude loop."""
    w = x[..., 10:13]
    if rate:
        rates = u[..., :3]
    else:
        error = (u[..., :2] - angles(x) + jnp.pi) % (2 * jnp.pi) - jnp.pi
        rates = jnp.concatenate((20 * error - 0.5 * w[..., :2], u[..., 2:3]), -1)
    alpha = (rates - w) * jnp.array([20.0, 20.0, 15.0])
    torque = (alpha @ P["J"].T + jnp.cross(w, w @ P["J"].T)) * ratio
    delta = torque @ ALLOC[:, 1:].T
    base = u[..., 3:4] * MAX_THRUST / 4
    room = jnp.where(delta > 0, MAX_THRUST / 4 - base, base)
    scale = jnp.max(jnp.abs(delta) / jnp.maximum(room, 1e-10), -1, keepdims=True)
    return rpm(jnp.maximum(base + delta / jnp.maximum(scale, 1.0), 0.0))


def integrate(q: jax.Array, dr: jax.Array) -> jax.Array:
    """Right multiply the quaternion by Exp(dr), with a finite gradient at zero."""
    angle = jnp.sqrt(jnp.maximum(jnp.sum(dr**2, -1, keepdims=True), 1e-12))
    v, s = dr * (jnp.sin(0.5 * angle) / angle), jnp.cos(0.5 * angle)
    a, b = q[..., :3], q[..., 3:4]
    raw = jnp.concatenate(
        (a * s + b * v + jnp.cross(a, v), b * s - jnp.sum(a * v, -1, keepdims=True)), -1
    )
    return raw / jnp.linalg.norm(raw, axis=-1, keepdims=True)


def tick(x: jax.Array, action: jax.Array, domain: jax.Array, *, rate: bool = False) -> jax.Array:
    """Advance the rigid body and four rotors by one 150 Hz tick under wind and thrust loss."""
    ratio, efficiency, wind = domain[..., :1], domain[..., 1:2], domain[..., 2:]
    motors = x[..., 13:]
    thrust = jnp.sum(K0 + motors * (K1 + K2 * motors), -1, keepdims=True)
    force = wind * ratio * MASS + rotation(x)[..., 2] * ((efficiency - 1.0) * thrust)
    _, _, acc, alpha, drpm = dynamics(
        x[..., :3],
        x[..., 3:7],
        x[..., 7:10],
        x[..., 10:13],
        controller(x, action, ratio, rate=rate),
        motors,
        dist_f=force,
        **P,
    )
    vel, w = x[..., 7:10] + H * acc, x[..., 10:13] + H * alpha
    return jnp.concatenate(
        (x[..., :3] + H * vel, integrate(x[..., 3:7], H * w), vel, w, motors + H * drpm), -1
    )


def step(
    x: jax.Array, prev: jax.Array, action: jax.Array, disturbance: jax.Array, *, rate: bool = False
) -> tuple[jax.Array, jax.Array]:
    """Return the final state and all six post-tick states for one 25 Hz decision.

    Apply the previous command for four 150 Hz ticks, then the current command.
    """

    def body(carry: jax.Array, inputs: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        i, d = inputs
        out = tick(carry, jnp.where(i < DELAY, prev, action), d, rate=rate)
        return out, out

    return jax.lax.scan(body, x, (jnp.arange(TICKS), disturbance))
