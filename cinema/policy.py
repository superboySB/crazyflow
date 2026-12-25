"""Reference-conditioned CTBR controller. No simulator forces or rotor speeds in the actor."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import physics as ph

SCALE = jnp.array([5.0, 4.0, 4.0, 3.0])
NOBS = 32


def init(key, width=96):
    def mat(i, m, n):
        return jax.random.normal(jax.random.fold_in(key, i), (m, n)) * (1.2 / m) ** 0.5

    return dict(
        w1=mat(1, NOBS, width),
        b1=jnp.zeros(width),
        w2=mat(2, width, width),
        b2=jnp.zeros(width),
        w3=mat(3, width, 4) * 0.02,
        b3=jnp.zeros(4),
        predictor=mat(4, width + 4, width),
    )


def mv(r, v):
    return (r @ v[..., None])[..., 0]


def observe(x, prev, ref):
    """ref is a desired [p,q,v,w] with feed-forward CTBR appended."""
    r = ph.rotation(x)
    d = ph.rotation(ref)
    body = r.mT
    pos = mv(body, ref[:, :3] - x[:, :3])
    vel = mv(body, ref[:, 7:10] - x[:, 7:10])
    rel = body @ d
    err = 0.5 * (rel - rel.mT)
    att = err[:, [2, 0, 1], [1, 2, 0]]
    w = x[:, 10:13]
    ff = ref[:, 13:]
    rates = ref[:, 10:13]
    # The last two groups describe tilt and remaining alignment even close to inversion.
    return jnp.concatenate(
        [
            pos,
            vel,
            att,
            (rates - w) * 0.3,
            rates * 0.2,
            mv(body, ref[:, 7:10]) * 0.3,
            (ff - ph.HOVER) / SCALE,
            (prev - ff) / SCALE,
            r[:, 2],
            rel.diagonal(axis1=-2, axis2=-1) - 1,
        ],
        -1,
    )


def encode(p, obs):
    h = jnp.tanh(obs @ p["w1"] + p["b1"])
    return jnp.tanh(h @ p["w2"] + p["b2"])


def command(p, obs, ff):
    """From [B,32] normalized features and [B,4] nominal CTBR to physical CTBR."""
    h = encode(p, obs)
    corr = jnp.tanh(h @ p["w3"] + p["b3"]) * SCALE
    # Weak feedback stabilizes the untrained model during long-horizon optimization.
    e = obs[:, :3] * 3.0 + obs[:, 3:6] * 2.7
    w = 6.0 * obs[:, 6:9]
    base = jnp.stack((e[:, 2], w[:, 0] - 0.57 * e[:, 1], w[:, 1] + 0.57 * e[:, 0], w[:, 2]), -1)
    return jnp.clip(ff + base + corr, ph.LOW, ph.HIGH), h


def camera(x, relative, previous):
    """Body bearing, log inverse range and its causal slope (state estimates, not pixels)."""

    def distance(v):
        return jnp.sqrt(jnp.maximum((v * v).sum(-1, keepdims=True), 1e-6))

    d = distance(relative)
    ray = mv(ph.rotation(x).mT, relative) / d
    log_scale = -jnp.log(d)
    slope = (log_scale + jnp.log(distance(previous))) / ph.DT
    return jnp.concatenate([ray, log_scale, jnp.clip(slope * 0.25, -2, 2)], -1)


def act(p, x, prev, ref, relative=None, previous=None):
    obs = observe(x, prev, ref)
    if p["w1"].shape[0] == NOBS + 5:
        if relative is None or previous is None:
            raise ValueError("supply the current and previous world subject offsets")
        obs = jnp.concatenate([obs, camera(x, relative, previous)], -1)
    return command(p, obs, ref[:, 13:])[0]


def save(path, p, **meta):
    np.savez(
        path,
        **{k: np.asarray(v) for k, v in p.items() if k != "predictor"},
        **{"meta_" + k: v for k, v in meta.items()},
    )


def load(path: Path):
    with np.load(path, allow_pickle=False) as data:
        p = {k: jnp.asarray(data[k]) for k in ("w1", "w2", "w3", "b1", "b2", "b3")}
    w = p["b1"].size
    n = p["w1"].shape[0]
    if n not in (NOBS, NOBS + 5):
        raise ValueError("unknown feature layout")
    for k, shape in dict(w1=(n, w), w2=(w, w), w3=(w, 4), b1=(w,), b2=(w,), b3=(4,)).items():
        if p[k].shape != shape or not np.isfinite(p[k]).all():
            raise ValueError(f"invalid actor array {k}")
    return p
