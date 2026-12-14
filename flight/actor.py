"""Torch-free online actor. The GRU receives visual features and attitude."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from zuanfeng import physics as ph
from zuanfeng import policy, vision


def raw(
    p: policy.Params, obs: jax.Array, history: jax.Array, mode: str = "student"
) -> tuple[jax.Array, jax.Array]:
    """Return unclipped commands and the updated GRU state for a batch."""

    def dense(a: jax.Array, name: str) -> jax.Array:
        return a @ p[name + ".weight"].T + p[name + ".bias"]

    def block(a: jax.Array, name: str) -> jax.Array:
        a = (a - a.mean(-1, keepdims=True)) * jax.lax.rsqrt(a.var(-1, keepdims=True) + 1e-5)
        return jax.nn.gelu(a * p[name + ".weight"] + p[name + ".bias"], approximate=False)

    if mode == "blind":
        obs = obs.at[:, :8].set(0.0)
    inputs = obs[:, :10]
    if "image.weight" in p:
        img = jnp.zeros_like(obs[:, 14:]) if mode == "blind" else obs[:, 14:]
        inputs = jnp.concatenate((inputs, jnp.tanh(dense(img, "image"))), -1)
    x = inputs @ p["gru.weight_ih_l0"].T + p["gru.bias_ih_l0"]
    h = history @ p["gru.weight_hh_l0"].T + p["gru.bias_hh_l0"]
    r, k, n = jnp.split(x, 3, -1)
    rr, kk, nn = jnp.split(h, 3, -1)
    keep = jax.nn.sigmoid(k + kk)
    h = keep * history + (1 - keep) * jnp.tanh(n + jax.nn.sigmoid(r + rr) * nn)
    z = dense(h, "project")
    m = dense(jax.nn.gelu(dense(z, "intent.0"), approximate=False), "intent.2")
    if mode == "zero":
        m = jnp.zeros_like(m)
    a = dense(obs[:, 10:14], "action")
    features = jnp.concatenate((z, m, z * m, a), -1)
    y = block(dense(features, "head.net.0"), "head.net.1")
    y = block(dense(y, "head.net.4"), "head.net.5")
    return dense(y, "head.net.7")[:, :4] * p["scale"] + p["center"], h


def predict(
    p: policy.Params, obs: jax.Array, history: jax.Array, mode: str = "student"
) -> tuple[jax.Array, jax.Array]:
    """Clip policy commands to the wide attitude limits and carry the GRU state."""
    u, h = raw(p, obs, history, mode)
    return jnp.clip(u, policy.OFFSET - policy.WIDE_SCALE, policy.OFFSET + policy.WIDE_SCALE), h


def step(
    p: policy.Params, rgb: jax.Array, rp: jax.Array, state: tuple[jax.Array, jax.Array] | None
) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
    """Predict one command from RGB and roll/pitch in radians.

    RGB has shape [batch, 60, 80, 3] with values in [0, 1]. Pass None on reset,
    then reuse the returned pair of previous commands and GRU states.
    """
    if state is None:
        state = (jnp.broadcast_to(ph.NEUTRAL, (len(rgb), 4)), jnp.zeros((len(rgb), 64)))
    prev, h = state
    obs = policy._inputs(vision.features(rgb), rp, prev)
    if "image.weight" in p:
        from .camera import thumbnail

        obs = jnp.concatenate((obs, thumbnail(rgb).reshape(len(rgb), -1) / 255), -1)
    u, h = predict(p, obs, h)
    return u, (u, h)


@jax.jit
def replay(p: policy.Params, obs: jax.Array | np.ndarray) -> jax.Array:
    """Replay batched observation sequences from a zero GRU state."""

    def body(h: jax.Array, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        u, h = raw(p, x, h)
        return h, u

    return jax.lax.scan(body, jnp.zeros((len(obs), 64)), obs.swapaxes(0, 1))[1].swapaxes(0, 1)


def load(path: str | Path) -> policy.Params:
    """Load the NPZ actor and check it against the exported reference sequence."""
    with np.load(path) as f:
        p = {k: jnp.asarray(f[k]) for k in f.files if not k.startswith("check_")}
        np.testing.assert_allclose(replay(p, f["check_x"]), f["check_u"], atol=2e-5, rtol=2e-5)
        return p
