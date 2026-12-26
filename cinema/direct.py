"""Direct 58-to-4 policy. The actor never receives a reference or a simulator object."""

import json
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import amp, flight, paper_task, scenes
from . import physics as ph
from .sector_decode import ranges
from .tb import log_record

SCALE = jnp.array([5.0, 4.0, 4.0, 3.0])
MODES = ("raw", "local", "range", "body", "decode")
DIMS = (58, 128, 128, 5)


def observe(x, prev, h, obs, mode):
    raw = paper_task.observation(x, prev, h, obs)
    if mode == "range":
        # Ablation: distance to first hit instead of the signed ray gap.
        return raw.at[:, 28:].set(amp.distances(jax.lax.stop_gradient(x), obs))
    return raw


def encode(z, mode):
    """Fixed change of coordinates using only entries of S12."""
    if z.ndim != 2 or z.shape[1] != DIMS[0]:
        raise ValueError("expected observations shaped [B,58]")
    v, w, prev = z[:, 6:9], z[:, 9:12], z[:, 12:16]
    h = z[:, 16:28].reshape(-1, 4, 3)
    rays = z[:, 28:]
    controls = (prev - ph.HOVER) / SCALE
    if mode == "raw":
        return jnp.concatenate(
            [z[:, :6], v / 4, w / 5, controls, z[:, 16:28] / 3, jnp.tanh(rays / 3)], -1
        )
    if mode not in MODES:
        raise ValueError("unknown encoder")
    a, b = z[:, :3], z[:, 3:6]
    up = jnp.cross(a, b)
    r = jnp.stack((a, b, up), 1)
    if mode == "body":
        # Full body axes avoid a yaw singularity during inversion.
        hist = h @ r
        rel = hist[:, 0]
        bearing = rel / jnp.sqrt((rel**2).sum(1, keepdims=True) + 1.0e-6)
        rates = (hist[:, :3] - hist[:, 1:]) / ph.DT
        return jnp.concatenate(
            [
                up,
                bearing,
                (r.mT @ v[..., None])[..., 0] / 3,
                w / 6,
                controls,
                rel / 2,
                rates.reshape(-1, 9) / 4,
                jnp.tanh(rays / 3) * 0.005,
            ],
            -1,
        )
    # Resolve heading via the forward axis. Vertical forward gets a finite fallback.
    yaw = jnp.arctan2(b[:, 0], jnp.where(a[:, 0] ** 2 + b[:, 0] ** 2 < 1e-12, 1.0, a[:, 0]))
    c, s = jnp.cos(yaw), jnp.sin(yaw)
    n = jnp.zeros_like(c)
    frame = jnp.stack([jnp.stack(row, 1) for row in ((c, s, n), (-s, c, n), (n, n, n + 1))], 1)
    vel = (frame @ v[..., None])[..., 0]
    hist = h @ frame.mT
    rel = hist[:, 0]
    rates = (hist[:, :3] - hist[:, 1:]) / ph.DT
    attitude = frame @ r
    orientation = jnp.concatenate([attitude[:, :2, 2] * 2, up[:, 2:3] - 1, up], -1)
    # Interpolate the circular fan at yaw-aligned angles.
    if mode == "decode":
        rays = ranges(rays)
        mode = "range"
    phase = yaw[:, None] * (15 / jnp.pi) + jnp.arange(30) - (0 if mode == "range" else 0.5)
    floor = jnp.floor(phase)
    idx = floor.astype(int)

    def at(i):
        return jnp.take_along_axis(rays, i % 30, axis=1)

    fan = at(idx) + (phase - floor) * (at(idx + 1) - at(idx))
    fan = jnp.exp(-jnp.maximum(fan, 0) * 1.25) if mode == "range" else jnp.tanh(fan) * 0.15
    return jnp.concatenate(
        [
            orientation,
            vel / 5,
            w / 6,
            controls * 0.5,
            rel - jnp.array([1.0, 0.0, 0.0]),
            rates.reshape(-1, 9) / 4,
            fan,
        ],
        -1,
    )


def action(p, z, mode):
    mean, _ = amp.actor(p, encode(z, mode))
    return jnp.clip(ph.HOVER + SCALE * mean, ph.LOW, ph.HIGH)


def initialize(x, target):
    return (
        x,
        jnp.broadcast_to(ph.HOVER, (len(x), 4)),
        jnp.repeat((target - x[:, :3])[:, None], 4, axis=1),
    )


def shift(h, rel):
    return jnp.concatenate([rel[:, None], h[:, :3]], 1)


@partial(jax.jit, static_argnames=("mode", "follow_mode", "switch"))
def fly(p, scene, mode, follow=None, follow_mode=None, switch=None):
    """Optional shot cut at switch (steps), keeping physics and history intact."""
    if follow is not None and (follow_mode is None or switch is None or switch < 1):
        raise ValueError("specify a valid cut and follow mode")

    def step(carry, pair):
        x, prev, h = carry
        t, target, later = pair

        def infer(params, encoder):
            return action(params, observe(x, prev, h, scene.obstacles, encoder), encoder)

        if follow is None:
            u = infer(p, mode)
        else:
            u = jax.lax.cond(t < switch, lambda: infer(p, mode), lambda: infer(follow, follow_mode))
        y, gap = flight.advance(x, u, scene.domain, target, later, scene.obstacles)
        return (y, u, shift(h, later - y[:, :3])), (y, u, gap)

    initial = initialize(scene.initial, scene.target[0])
    _, (x, u, gap) = jax.lax.scan(
        step, initial, (jnp.arange(len(scene.target) - 1), scene.target[:-1], scene.target[1:])
    )
    first = flight.clearance(scene.initial[:, :3], scene.target[0], scene.obstacles)
    return (
        jnp.concatenate([scene.initial[None], x]),
        jnp.concatenate([u, u[-1:]]),
        jnp.concatenate([first[None], gap]),
    )


def save(path, p, mode, style, step, **extra):
    np.savez(
        path,
        mode=mode,
        style=style,
        step=step,
        **{f"p_{k}": np.asarray(v) for k, v in p.items()},
        **extra,
    )


def load(path):
    with np.load(path, allow_pickle=False) as f:
        mode, style = str(f["mode"]), str(f["style"])
        if style not in scenes.STYLES:
            raise ValueError("invalid style")
        if mode not in MODES:
            raise ValueError("invalid encoder")
        p = {}
        for i, (a, b) in enumerate(zip(DIMS, DIMS[1:])):
            for k, shape in ((f"w{i}", (a, b)), (f"b{i}", (b,))):
                arr = f[f"p_{k}"].astype(np.float32)
                if arr.shape != shape or not np.isfinite(arr).all():
                    raise ValueError(f"invalid parameter {k}")
                p[k] = jnp.asarray(arr, dtype=jnp.float32)
        return p, mode, style


def setup(args, names):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = dict(vars(args), device=str(jax.devices()[0]), update_names=names)
    with (out / "config.json").open("x") as f:
        print(json.dumps(cfg, indent=2, default=str), file=f)
    print(cfg, flush=True)
    return cfg


def report(cfg, step, seconds, rows, **extra):
    avg = np.asarray(rows).mean(0)
    if not np.isfinite(avg).all():
        raise FloatingPointError(f"nonfinite training at {step}")
    data = dict(
        step=step,
        seconds=round(seconds, 2),
        samples=cfg["batch"] * cfg["horizon"] * step,
        update=avg.tolist(),
        **extra,
    )
    out = Path(cfg["out"])
    log_record(out, data, cfg)
    with (out / "metrics.jsonl").open("a") as f:
        print(json.dumps(data, allow_nan=False), file=f)
    print(json.dumps(data), flush=True)
    rows.clear()
