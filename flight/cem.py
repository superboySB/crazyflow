"""Visual world-model MPC with Gaussian cross-entropy search over two control knots."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from zuanfeng import policy, vision

from .camera import thumbnail

type _State = tuple[Array, Array]


def observe(p: policy.Params, x: Array, thumb: Array, history: Array) -> tuple[Array, Array, Array]:
    """Reproduce the causal PyTorch GRU and both heads, with no access to true pose."""

    def dense(a: Array, name: str) -> Array:
        return a @ p[name + ".weight"].T + p[name + ".bias"]

    image = jnp.tanh(dense(thumb.astype(jnp.float32) / 255.0, "image"))
    feat = jnp.concatenate((x, image), -1)
    r, k, n = jnp.split(feat @ p["gru.weight_ih_l0"].T + p["gru.bias_ih_l0"], 3, -1)
    rr, kk, nn = jnp.split(history @ p["gru.weight_hh_l0"].T + p["gru.bias_hh_l0"], 3, -1)
    keep = jax.nn.sigmoid(k + kk)
    h = keep * history + (1 - keep) * jnp.tanh(n + jax.nn.sigmoid(r + rr) * nn)
    out = dense(jax.nn.silu(dense(h, "out.0")), "out.2").reshape(len(h), 2, -1, 3)
    return out[:, 0], out[:, 1], h


def load(path: Path, penalty: float = 0.025) -> policy.Params:
    """Check the complete 32-step recurrent conversion before CEM evaluation."""
    with np.load(path) as f:
        # Row indices are command times, columns are prediction times.
        response = f["response"].reshape(10, 3, 10, 3).transpose(0, 2, 1, 3)
        if not np.isfinite(response).all() or response[np.tril_indices(10, -1)].any():
            raise ValueError(f"Invalid or noncausal action response: {path}")
        p = {k: jnp.asarray(f[k]) for k in f if not k.startswith("check_")}

        def body(h: Array, data: _State) -> tuple[Array, _State]:
            u, x, new = observe(p, data[0], data[1], h)
            return new, (u, x)

        batch = len(f["check_x"])
        xs = f["check_x"].swapaxes(0, 1), f["check_thumb"].reshape(batch, 32, -1).swapaxes(0, 1)
        _, outputs = jax.lax.scan(body, jnp.zeros((batch, 64)), xs)
        for value, k in zip(outputs, ["check_plan", "check_free"], strict=True):
            np.testing.assert_allclose(
                np.asarray(value).swapaxes(0, 1), f[k], atol=6.0e-5, rtol=3.0e-5
            )
    p["penalty"] = jnp.array(penalty, jnp.float32)
    return p


def trajectory(p: policy.Params, free: Array, actions: Array) -> Array:
    """Predict metric XYZ under each proposed future roll/pitch/thrust sequence."""
    b, n, h, _ = actions.shape
    effect = (actions - p["center"]).reshape(b, n, -1) @ p["response"]
    return free[:, None] * p["pos_scale"] + effect.reshape(b, n, h, 3)


def search(p: policy.Params, proposal: Array, free: Array, key: Array) -> Array:
    """Minimize predicted off-centre traversal and deviation from the visual proposal.

    The temporal emphasis uses predicted forward positions from the nominal trajectory.
    Candidates cannot game this objective by predicting a delayed crossing.
    """
    b, h, _ = proposal.shape
    idx = jnp.array([0, 1, 3])
    lo = (policy.OFFSET - policy.WIDE_SCALE)[idx]
    hi = (policy.OFFSET + policy.WIDE_SCALE)[idx]
    nominal = jnp.clip(proposal * p["scale"] + p["center"], lo, hi)
    predicted_x = trajectory(p, free, nominal[:, None])[:, :, :, 0]
    weights = jnp.exp(-0.5 * (predicted_x / 0.15) ** 2)
    excitation = jnp.array([0.034, 0.021, 0.021])

    def candidate(v: Array) -> Array:
        offsets = jnp.repeat(v, h // 2, axis=2)
        return jnp.clip(nominal[:, None] + offsets * excitation, lo, hi)

    def iteration(carry: _State, i: Array) -> tuple[_State, None]:
        mu, sigma = carry
        jitter = jax.random.normal(jax.random.fold_in(key, i), (b, 64, 2, 3))
        samples = mu + sigma * jitter
        samples = samples.at[:, 0].set(0.0).at[:, 1].set(mu[:, 0])
        xyz = trajectory(p, free, candidate(samples))
        normalized = xyz[..., 1:] / jnp.array([0.055, 0.043])
        position_cost = (weights * jnp.sum(normalized**2, -1)).mean(-1)
        cost = position_cost + p["penalty"] * jnp.mean(samples**2, (-1, -2))
        _, indices = jax.lax.top_k(-cost, 8)
        elite = jnp.take_along_axis(samples, indices[..., None, None], axis=1)
        return (elite.mean(1, keepdims=True), elite.std(1, keepdims=True).clip(0.05, 2.0)), None

    start = jnp.zeros((b, 1, 2, 3))
    (mean, _), _ = jax.lax.scan(iteration, (start, jnp.ones_like(start)), jnp.arange(3))
    return jnp.where(p["penalty"] < 0, nominal[:, 0], candidate(mean)[:, 0, 0])


def step(p: policy.Params, rgb: Array, rp: Array, state: _State, i: Array, key: Array) -> _State:
    """Run ten-step planning and apply only the first command before observing again."""
    del i
    previous, h = state
    x = policy._inputs(vision.features(rgb), rp, previous)
    proposal, free, h = observe(p, x, thumbnail(rgb).reshape(len(rp), -1), h)
    a = search(p, proposal, free, key)
    u = jnp.stack([a[:, 0], a[:, 1], jnp.zeros_like(a[:, 0]), a[:, 2]], -1)
    return u, (u, h)
