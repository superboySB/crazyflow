"""Stateless JAX functions for the published RAPTOR controller and its control clock."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .weights import load_weights as load_weights


class State(NamedTuple):
    hidden: jax.Array
    previous_action: jax.Array
    history: jax.Array
    phase: jax.Array
    count: jax.Array


def reset(p, batch_shape=(), previous_action=0.0):
    """Start a new sequence. The PX4 port supplies zero as the first action."""
    shape = (batch_shape,) if isinstance(batch_shape, int) else tuple(batch_shape)
    hidden = jnp.broadcast_to(p["initial_hidden"], shape + (16,))
    action = jnp.broadcast_to(jnp.asarray(previous_action, dtype=hidden.dtype), shape + (4,))
    zero = jnp.zeros(shape, dtype=jnp.int32)
    return State(hidden, action, action, zero, zero)


def _matmul(x, y):
    return jnp.matmul(x, y, precision=jax.lax.Precision.HIGHEST)


def policy(p, hidden, obs22):
    """One native step, preserving the original unsquashed linear action head."""
    x = jax.nn.relu(_matmul(obs22, p["input_weight"].T) + p["input_bias"])
    wh = _matmul(hidden, p["gru_weight_hh"].T)
    wi = _matmul(x, p["gru_weight_ih"].T)
    bh, bi = p["gru_bias_hh"], p["gru_bias_ih"]
    rz = jax.nn.sigmoid(wh[..., :32] + wi[..., :32] + bh[:32] + bi[:32])
    r, z = jnp.split(rz, 2, axis=-1)
    n = jnp.tanh(r * (wh[..., 32:] + bh[32:]) + wi[..., 32:] + bi[32:])
    new = z * hidden + (1.0 - z) * n
    return new, _matmul(new, p["output_weight"].T) + p["output_bias"]


def _yaw_inverse(yaw):
    c, s = jnp.cos(yaw), jnp.sin(yaw)
    z, o = jnp.zeros_like(c), jnp.ones_like(c)
    return jnp.stack((c, s, z, -s, c, z, z, z, o), axis=-1).reshape(c.shape + (3, 3))


def observation(
    position,
    rotation,
    velocity,
    angular_velocity,
    target_position,
    target_velocity,
    target_yaw,
    previous_action,
    clip_errors=True,
):
    """ENU world, FLU body. Rotation maps body columns into world coordinates."""
    inv = _yaw_inverse(target_yaw)
    dp = _matmul(inv, (position - target_position)[..., None])[..., 0]
    dv = _matmul(inv, (velocity - target_velocity)[..., None])[..., 0]
    dp = jnp.where(clip_errors, jnp.clip(dp, -0.5, 0.5), dp)
    dv = jnp.where(clip_errors, jnp.clip(dv, -1.0, 1.0), dv)
    r = _matmul(inv, rotation)
    terms = (dp, r.reshape(r.shape[:-2] + (9,)), dv, angular_velocity, previous_action)
    shape = jnp.broadcast_shapes(*(v.shape[:-1] for v in terms))
    return jnp.concatenate([jnp.broadcast_to(v, shape + (v.shape[-1],)) for v in terms], -1)


def observation_ned(
    position,
    rotation,
    velocity,
    angular_velocity,
    target_position,
    target_velocity,
    target_yaw,
    previous_action,
    clip_errors=True,
):
    """NED world, FRD body, PX4 yaw. Previous action is still in RAPTOR motor order."""
    sign = jnp.array([1.0, -1.0, -1.0], dtype=rotation.dtype)
    return observation(
        position * sign,
        sign[:, None] * rotation * sign,
        velocity * sign,
        angular_velocity * sign,
        target_position * sign,
        target_velocity * sign,
        -target_yaw,
        previous_action,
        clip_errors,
    )


def to_px4_motors(raw):
    """Normalized PX4 Quadrotor X motor commands. Crazyflow uses the original order."""
    return 0.5 * (jnp.clip(raw[..., jnp.array([0, 2, 3, 1])], -1.0, 1.0) + 1.0)


def step(
    p,
    state,
    position,
    rotation,
    velocity,
    angular_velocity,
    target_position,
    target_velocity,
    target_yaw,
    ratio=1,
    clip_history=True,
    clip_errors=True,
):
    """Evaluate on every tick. Commit GRU state only on ticks 0, ratio, 2*ratio, ...

    Supply a positive integer ratio for a regular clock. E.g. ratio=5 for 500 Hz.
    'history' in the returned state is exactly what the policy just saw.
    """
    if isinstance(ratio, (int, float)) and (not isinstance(ratio, int) or ratio < 1):
        raise ValueError("ratio must be a positive integer")
    n = state.count[..., None].astype(state.history.dtype)
    history = (state.history * n + state.previous_action) / (n + 1.0)
    obs = observation(
        position,
        rotation,
        velocity,
        angular_velocity,
        target_position,
        target_velocity,
        target_yaw,
        history,
        clip_errors,
    )
    candidate, raw = policy(p, state.hidden, obs)
    native = state.phase == 0
    hidden = jnp.where(native[..., None], candidate, state.hidden)
    previous = jnp.where(clip_history, jnp.clip(raw, -1.0, 1.0), raw)
    phase = jnp.where(state.phase + 1 >= ratio, 0, state.phase + 1)
    count = jnp.where(native, 0, state.count + 1)
    return State(hidden, previous, history, phase, count), raw
