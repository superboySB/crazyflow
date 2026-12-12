"""Feed-forward residual tracking and a separate camera-only student."""

import jax
import jax.numpy as jnp
import numpy as np

from . import physics as ph
from .vision import FEATURE_DIM

LIMIT = jnp.array([jnp.pi / 6, jnp.pi / 6, jnp.pi / 1.5, 1.0])
SCALE = jnp.array([0.35, 0.32, 0.35, 0.26])
HISTORY = 5
RGB_DIM = HISTORY * (FEATURE_DIM + 2 + 4)
STATE_DIM = 3 + 3 + 2 + 3 + 4 + 4 + 3 + 4 + 4


def init(key, dims, last_scale=0.04):
    def layer(k, i, o, scale):
        return jax.random.normal(k, (i, o)) * (scale / jnp.sqrt(float(i))), jnp.zeros(o)

    return tuple(
        layer(k, i, o, last_scale if n == len(dims) - 2 else 1.2)
        for n, (k, i, o) in enumerate(zip(jax.random.split(key, len(dims) - 1), dims, dims[1:]))
    )


def mlp(params, obs):
    for w, b in params[:-1]:
        obs = jax.nn.silu(obs @ w + b)
    w, b = params[-1]
    return obs @ w + b


def observation(x, prev, ref, ff, roll, t):
    roll = jnp.broadcast_to(roll, x.shape[:-1])
    ep = ref[..., :3] - x[..., :3]
    ev = ref[..., 3:6] - x[..., 7:10]
    phase = jnp.stack(
        [
            roll * 2,
            jnp.broadcast_to((t - 20) * 0.1, roll.shape),
            jnp.broadcast_to(jnp.exp(-(((t - 18) / 5) ** 2)), roll.shape),
        ],
        -1,
    )
    rp = ph.angles(x)
    obs = jnp.concatenate(
        (
            ep * 8,
            ev * 2,
            rp * 3,
            x[..., 10:13] * 0.25,
            (x[..., 13:] - 16000) / 3000,
            (prev - ph.NEUTRAL) * 3,
            phase,
            (ref[..., 6:] - ph.NEUTRAL) * 3,
            (ff - ph.NEUTRAL) * 3,
        ),
        -1,
    )
    # Small position/velocity stabilizer around the flatness feed-forward.
    pd = jnp.stack(
        (
            -1.3 * ep[..., 1] - 0.45 * ev[..., 1],
            1.3 * ep[..., 0] + 0.45 * ev[..., 0],
            jnp.zeros_like(roll),
            1.2 * ep[..., 2] + 0.4 * ev[..., 2],
        ),
        -1,
    )
    return obs, ff + pd


def visual_observation(image, rp, prev, history):
    from .vision import features

    one = jnp.concatenate((features(image), rp * 3, (prev - ph.NEUTRAL) * 3), -1)
    return jnp.concatenate((one, history[..., : -one.shape[-1]]), -1)


def command(base, raw):
    if raw.shape[-1] == 8:
        # Start with the narrow command range of the original visual actor.
        # A second zero-initialized head can use the rest of the actuator range.
        base = base + jnp.array([0.22, 0.24, 0.25, 0.21]) * jnp.tanh(raw[..., 4:])
        raw = raw[..., :4]
    return jnp.clip(base + SCALE * jnp.tanh(raw), -LIMIT.at[3].set(0.0), LIMIT)


def expand_rgb(params, frames):
    """Add zero-connected history and a new action head without changing the initial policy."""
    if isinstance(params, dict):
        raise ValueError("--frames only applies to a feed-forward RGB policy")
    layers = list(params)
    w, b = layers[0]
    extra = frames * (FEATURE_DIM + 6) - w.shape[0]
    if extra < 0:
        raise ValueError("history cannot be truncated during expansion")
    layers[0] = jnp.pad(w, ((0, extra), (0, 0))), b
    w, b = layers[-1]
    if b.size == 4:
        layers[-1] = jnp.pad(w, ((0, 0), (0, 4))), jnp.pad(b, (0, 4))
    return tuple(layers)


def empty_history(params, batch):
    if isinstance(params, dict):
        from . import dagger

        return dagger.empty_history(params, batch)
    return jnp.zeros((batch, params[0][0].shape[0]))


def visual_step(params, image, rp, prev, history):
    """One RGB inference. This function has no simulator state or reference inputs."""
    if isinstance(params, dict):
        from . import dagger

        return dagger.step(params, image, rp, prev, history)
    obs = visual_observation(image, rp, prev, history)
    return command(ph.NEUTRAL, mlp(params, obs)), obs


def save(path, kind, params):
    if isinstance(params, dict):
        np.savez(path, kind=kind, **{k: np.asarray(v) for k, v in params.items()})
        return
    arrays = {f"{n}{i}": np.asarray(a) for i, pair in enumerate(params) for n, a in zip("wb", pair)}
    np.savez(path, kind=kind, **arrays)


def load_policy(path):
    if str(path) in ("observer", "pd"):
        return str(path), ()
    with np.load(path, allow_pickle=False) as d:
        kind = str(d["kind"])
        if kind not in ("rgb", "state"):
            raise ValueError(f"Unknown policy kind {kind}")
        if kind == "rgb" and "gru_w" in d:
            return kind, {k: jnp.asarray(d[k]) for k in d.files if k != "kind"}
        params = tuple(
            (jnp.asarray(d[f"w{i}"]), jnp.asarray(d[f"b{i}"]))
            for i in range((len(d.files) - 1) // 2)
        )
    return kind, params
