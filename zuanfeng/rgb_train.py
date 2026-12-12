"""Fine-tune RGB flight by differentiating through the camera and physical passage."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import physics as ph
from . import policy as net
from . import task
from .rollout import rollout
from .tb import log_record
from .train import optimizer, update

VALID_SEED = 40003
FIELDS = (
    "success",
    "narrow",
    "gust",
    "combined",
    "steep",
    "margin_mm",
    "tilt_deg",
    "cost",
    "collision",
)


def validation(params, batch):
    """Four validation conditions sharing initial states, light and OU innovations."""

    def one(h, d):
        s = task.sample(jax.random.key(VALID_SEED), batch, domain=d, height=h)
        tr = rollout(params, s, "rgb")
        info = task.assess(tr.ticks, s)
        steep = jnp.abs(s.roll) > jnp.pi / 9
        x = tr.ticks.reshape((-1, batch, 17))
        gate = x[jnp.argmin(jnp.abs(x[..., 0]), axis=0), jnp.arange(batch)]
        tilt = jnp.abs(ph.angles(gate)[:, 0] - s.roll)
        return jnp.array(
            [
                info["success"].mean(),
                (steep & info["success"]).sum() / jnp.maximum(steep.sum(), 1),
                jnp.where(jnp.isfinite(info["margin"]), info["margin"], -0.2).mean() * 1000,
                jnp.rad2deg(tilt.mean()),
                tr.cost.mean(),
                info["collision"].mean(),
            ]
        )

    scores = jax.lax.map(
        lambda c: one(c[0], c[1]), jnp.array([[0.11, 1.0], [0.08, 1.0], [0.11, 1.5], [0.08, 1.5]])
    )
    return jnp.concatenate([scores[:, 0], scores[0, 1:]])


def costs(tr, s):
    """Dense shaping and worst-point clearance through a virtual 8 cm opening."""
    x = tr.ticks.reshape((-1, tr.ticks.shape[2], 17))
    overlap, margin = task.geometry(x, s.roll, jnp.array([0.2, 0.04]))
    basis = task.frame(s.roll)
    local = (basis @ x[..., :3, None])[..., 0]
    # Yaw-independent short-axis projection error.
    mismatch = (basis @ ph.rotation(x))[..., 2, :2]
    near = jax.lax.stop_gradient(jax.nn.softmax(-0.5 * (x[..., 0] / 0.055) ** 2, axis=0))
    error = 700 * local[..., 2] ** 2 + 4 * local[..., 1] ** 2 + 1.6 * jnp.sum(mismatch**2, -1)
    center = (near * error).sum(0)
    deficit = jnp.where(overlap, 0.005 - margin, -1.0)
    w = jax.lax.stop_gradient(jax.nn.softmax(deficit / 0.002, axis=0))
    loss = (w * (0.003 * jax.nn.softplus(deficit / 0.003) / 0.020) ** 2).sum(0)
    return tr.cost.mean(0), center, loss


def make_step(args, params):
    tx = optimizer(args.lr, args.steps)

    def step(carry, key):
        p, state = carry
        k, h, d = jax.random.split(key, 3)
        height = jax.random.uniform(h, (args.batch,), minval=0.078, maxval=0.122)
        domain = jax.random.uniform(d, (args.batch, 1), minval=0.9, maxval=args.domain)
        scene = task.sample(k, args.batch, height=height, domain=domain)

        def loss(actor):
            tr = rollout(
                actor,
                scene,
                "rgb",
                augment=True,
                stable_grad=args.stabilize,
                solid=round(args.batch * args.solid),
                pixel_jitter=args.pixel_jitter,
                detach_solid=args.detach_solid,
            )
            tracking, center, violation = costs(tr, scene)
            combined = args.tracking * tracking + center + args.clearance * violation
            if args.stabilize:
                # Robust loss keeps a badly missed gate from dominating a batch.
                combined = 0.4 * (jnp.sqrt(1 + combined / 0.2) - 1.0)
            return combined.mean(), (tracking.mean(), center.mean(), violation.mean())

        (value, parts), g = jax.value_and_grad(loss, has_aux=True)(p)
        return update(tx, p, state, g), jnp.array([value, optax.global_norm(g), *parts])

    return (params, tx.init(params)), jax.jit(step)


def train(args):
    kind, actor = net.load_policy(args.init)
    if kind != "rgb":
        raise ValueError("a camera policy is required")
    if args.frames:
        actor = net.expand_rgb(actor, args.frames)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    config = {
        **vars(args),
        "method": "bptt",
        "obs": "rgb",
        "device": jax.devices()[0].device_kind,
        "init_hash": hashlib.sha256(Path(args.init).read_bytes()).hexdigest(),
        "validation_seed": VALID_SEED,
        "box_half_m": task.BOX.tolist(),
        "jax": jax.__version__,
        "update_names": ["objective", "gradient_norm", "tracking", "center", "violation"],
    }
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(json.dumps(config))
    carry, step = make_step(args, actor)
    validate = jax.jit(lambda p: validation(p, args.val_batch))
    key = jax.random.key(args.seed)
    start = time.monotonic()
    best = -np.inf
    values = None
    for i in range(args.steps + 1):
        if i:
            carry, values = step(carry, jax.random.fold_in(key, i))
        if i % args.interval == 0 or i == args.steps:
            stats = np.asarray(validate(carry[0]))
            score = float(stats[:4] @ np.array([0.4, 0.2, 0.2, 0.2]))
            row = dict(zip(FIELDS, map(float, stats)))
            row.update(
                score=score,
                step=i,
                seconds=round(time.monotonic() - start, 3),
                samples=i * args.batch * task.N,
                update=np.asarray(values).tolist() if i else [],
            )
            if not np.isfinite(stats).all() or not np.isfinite(row["update"]).all():
                raise ArithmeticError("nonfinite weights or metrics")
            with (out / "curve.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
            log_record(out, row, config)
            print(json.dumps(row))
            if score > best:
                best = score
                (out / "best.json").write_text(json.dumps(row, indent=2) + "\n")
                net.save(out / "best.npz", "rgb", carry[0])
            net.save(out / "last.npz", "rgb", carry[0])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--init", default="assets/policies/rgb.npz")
    p.add_argument("--output", required=True)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--interval", type=int, default=100)
    p.add_argument("--val-batch", type=int, default=1024)
    p.add_argument("--lr", type=float, default=0.00024)
    p.add_argument(
        "--frames", type=int, default=0, help="expand action head and use this many frames"
    )
    p.add_argument("--seed", type=int, default=51)
    p.add_argument("--domain", type=float, default=1.65)
    p.add_argument("--tracking", type=float, default=0.5)
    p.add_argument("--clearance", type=float, default=0.12)
    p.add_argument(
        "--solid", type=float, default=0.0, help="batch fraction with solid LED rasterization"
    )
    p.add_argument("--pixel-jitter", type=float, default=0.16)
    p.add_argument("--detach-solid", action="store_true")
    p.add_argument("--stabilize", action="store_true")
    args = p.parse_args()
    if (
        min(args.steps, args.interval, args.batch, args.val_batch, args.lr) <= 0
        or args.domain < 0.9
    ):
        p.error("positive sizes, rate and maximum domain >=0.9 required")
    if not 0 <= args.solid <= 1:
        p.error("--solid requires a fraction in [0, 1]")
    if args.detach_solid and not round(args.solid * args.batch):
        p.error("--detach-solid requires at least one solid camera")
    if min(args.pixel_jitter, args.frames, args.tracking, args.clearance) < 0:
        p.error("jitter, frame count and cost weights must be nonnegative")
    train(args)


if __name__ == "__main__":
    main()
