"""End-to-end mixed-profile BPTT. Train on all physical edges with a shared actor."""

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import Array

from experiments.gap.fov_bptt.study import auxiliary, config
from experiments.gap.run import SOURCE, STOP, scene
from zuanfeng import bundle, physics, policy, task, train, vision
from zuanfeng.rollout import Trace

from . import geometry as geo

# First coefficient weights current-state alignment. The second scales the prediction
# gradient entering the actor. Every arm still fits the separate prediction head.
ARMS = {"bptt": (0.0, 0.0), "align": (10.0, 0.0), "predict": (0.0, 10.0), "temporal": (0.0, 1.0)}


def outlines(half: Array, kinds: Array) -> tuple[Array, Array, Array, Array]:
    """Select each scene's aperture vertices, outward normals, LED centers and edge mask.

    Each row uses its own half-width and half-height in metres. Repeating the first
    vertex closes the polygon and gives all six shapes a common 16-edge layout.
    """
    arrays = []
    for i in range(6):
        v = geo.vertices(half, i)
        n = geo.normals(v)
        led = geo.led_centers(v)
        count = v.shape[1]

        def pad(x: Array) -> Array:
            return jnp.concatenate((x, jnp.repeat(x[:, :1], 16 - count, axis=1)), axis=1)

        arrays.append(
            (pad(v), pad(n), pad(led), jnp.broadcast_to(jnp.arange(16) < count, (len(v), 16)))
        )
    return jax.tree.map(lambda *xs: jnp.stack(xs)[kinds, jnp.arange(len(half))], *arrays)


def boundary(
    x: Array, roll: Array, outline: tuple[Array, Array, Array, Array]
) -> tuple[Array, Array]:
    """Return wall overlap and the smallest signed box-to-edge clearance in metres."""
    v, n, _, active = outline
    basis = task.frame(roll)
    local = (basis @ x[..., :3, None])[..., 0]
    body = basis @ physics.rotation(x)
    overlap = jnp.abs(local[..., 0]) <= task.WALL_HALF + jnp.abs(body[..., 0, :]) @ task.BOX
    allowance = (n * (v - local[..., None, 1:])).sum(-1)
    support = jnp.abs(n @ body[..., 1:, :]) @ task.BOX
    return overlap, jnp.min(jnp.where(active, allowance - support, 1.0), -1)


def record(
    actor: policy.Params, s: task.Scene, outline: tuple[Array, Array, Array, Array]
) -> tuple[Trace, Array, Array, Array]:
    """Roll out the actor and collect the physics trace, two observation streams and actions.

    Both streams share the actor's poses, exposure keys and previous commands.
    Detached copies allow the auxiliary loss to train on this trajectory without
    backpropagating through its images or commands.
    """

    # The rectangular rendering is training supervision. The actor observes only its polygon.
    def sense(x: Array, prev: Array, h: Array, i: Array) -> tuple[Array, Array, Array, Array]:
        camera = jnp.where(x[:, 0:1] < -0.27, x, STOP(x))
        r = physics.rotation(camera)
        k = s.sensor_keys[i]
        q = vision.features(geo.render_led(camera[:, :3], r, s.roll, outline[2], k, outline[3]))
        ref = vision.features(vision.render(camera[:, :3], r, s.roll, s.half, k))
        rp = physics.angles(x)
        obs = policy._inputs(q, rp, prev)
        command, h = policy._act(actor, obs, h)
        return command, h, STOP(obs), STOP(policy._inputs(ref, rp, prev))

    act = jax.checkpoint(sense, prevent_cse=False)

    def step(
        state: tuple[Array, Array, Array], i: Array
    ) -> tuple[tuple[Array, Array, Array], tuple[Trace, Array, Array, Array]]:
        x, prev, h = state
        u, h, obs, ref = act(x, prev, h, i)
        y, ticks = physics.step(x, prev, u, s.disturbances[i])
        cost = task.cost(y, s.ref[i + 1], s.roll, u, prev, i)
        return (y, u, h), (Trace(cost, ticks), obs, ref, STOP(u))

    n = len(s.initial)
    init = (s.initial, jnp.broadcast_to(physics.NEUTRAL, (n, 4)), policy.empty_history(actor, n))
    return jax.lax.scan(step, init, jnp.arange(task.N))[1]


def trainer(args: argparse.Namespace) -> tuple[Callable, Callable]:
    """Build the initializer and compiled training loop for parallel seed and loss trials."""
    cfg = config(args)
    cfg.lat = args.lat
    tx = train.optimizer(cfg.lr, cfg.steps)
    htx = optax.adam(0.002)

    def init(actor: policy.Params, seed: int) -> tuple:
        k1, k2 = jax.random.split(jax.random.key(seed + 10000))
        head = (
            jax.random.normal(k1, (100, 96)) * 0.1,
            jnp.zeros(96),
            0.01 * jax.random.normal(k2, (96, 96)) / 96**0.5,
            jnp.zeros(96),
        )
        return actor, tx.init(actor), actor, head, htx.init(head)

    def objective(
        actor: policy.Params,
        head: tuple[Array, ...],
        teacher: policy.Params,
        s: task.Scene,
        coeff: Array,
        kinds: Array,
    ) -> tuple[Array, Array]:
        outline = outlines(s.half, kinds)
        tr, obs, ref, u = record(actor, s, outline)

        def geometry(x: Array, roll: Array, half: Array) -> tuple[Array, Array]:
            # crossing_loss supplies half-sizes, already included in the sampled outline.
            return boundary(x, roll, outline)

        task_loss, _ = train.crossing_loss(tr, s, cfg, geometry=geometry)
        target = jnp.where(coeff[2] > 0, obs, ref) if "temporal" in args.arms else ref
        # Transitions 1..16. Temporal arm uses the original shape at the next pose.
        extra, stats = auxiliary(
            actor, head, teacher, obs, target, jnp.ones(obs.shape[:2], bool), u, coeff
        )
        return task_loss + extra, jnp.array([task_loss, stats[0], stats[1]])

    grad = jax.value_and_grad(objective, (0, 1), has_aux=True)

    def chunk(
        state: tuple, teacher: policy.Params, key: Array, coeff: Array, start: Array
    ) -> tuple[tuple, Array]:
        def step(carry: tuple, i: Array) -> tuple[tuple, Array]:
            actor, opt, avg, head, hopt = carry
            k1, k2 = jax.random.split(jax.random.fold_in(key, i))
            s = scene(k1, cfg.batch, True)
            # Equal counts per shape, with the same assignment across arms of each seed.
            kinds = jax.random.permutation(k2, jnp.arange(cfg.batch) % 6)
            (_, metrics), (g, hg) = grad(actor, head, teacher, s, coeff, kinds)
            updated, opt = train.update(tx, actor, opt, g)
            actor = {
                k: (
                    v
                    if k.startswith(("acro", "fuse", "hidden"))
                    else actor[k] + cfg.wide * (v - actor[k])
                )
                for k, v in updated.items()
            }
            avg = jax.tree.map(lambda x, y: x + (y - x) * (1 - cfg.ema), avg, actor)
            head, hopt = train.update(htx, head, hopt, hg)
            return (actor, opt, avg, head, hopt), metrics

        return jax.lax.scan(step, state, start + 1 + jnp.arange(args.chunk))

    return init, jax.jit(jax.vmap(chunk, in_axes=(0, None, 0, 0, None)))


@jax.jit
def evaluate(actor: policy.Params, key: Array, kind: Array) -> tuple[Array, Array, Array]:
    """Score 128 flights of one shape and return success, minimum clearance and validity."""
    s = scene(key, 128, False)
    outline = outlines(s.half, jnp.full(128, kind))
    tr, _, _, _ = record(actor, s, outline)
    x = tr.ticks.reshape(-1, 128, 17)
    overlap, margin = boundary(x, s.roll, outline)
    # All other criteria are the same as task.assess.
    base = task.assess(tr.ticks, s)
    minimum = jnp.min(jnp.where(overlap, margin, jnp.inf), 0)
    ok = base["passed"] & base["valid"] & ~base["grounded"] & (minimum > 0)
    return ok, minimum, base["valid"]


def main() -> None:
    """Train or load averaged actors and save paired outcomes for all six apertures."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--lr", type=float, default=2.7e-5)
    ap.add_argument("--lat", type=float, default=26.0)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--chunk", type=int, default=100)
    ap.add_argument("--seeds", nargs="+", type=int, default=[571])
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=["bptt", "align", "predict"])
    ap.add_argument("--map", type=int, default=987010)
    ap.add_argument("--eval-batches", type=int, default=16)
    ap.add_argument("--models", type=Path)
    args = ap.parse_args()
    assert args.steps % args.chunk == 0 and args.batch % 6 == 0
    args.out.mkdir(exist_ok=False, parents=True)
    params = {
        **vars(args),
        "device": jax.devices()[0].device_kind,
        "config": {**vars(config(args)), "lat": args.lat},
    }
    (args.out / "config.json").write_text(json.dumps(params, indent=2, default=str) + "\n")
    actor = jax.tree.map(jnp.asarray, bundle.extract(SOURCE, 3))
    trials = [(s, m) for s in args.seeds for m in args.arms]
    labels = [f"seed{s}-{m}" for s, m in trials]
    start = time.monotonic()
    init, fit = trainer(args)
    states = jax.tree.map(lambda *rows: jnp.stack(rows), *[init(actor, s) for s, m in trials])
    keys = jnp.stack([jax.random.key(s) for s, m in trials])
    # A third entry selects whether the frozen teacher sees the actual polygon.
    weights = jnp.array([(*ARMS[m], float(m == "temporal")) for s, m in trials])
    print(labels, params["device"])
    if not args.models:
        with (args.out / "trace.jsonl").open("w") as f:
            for step in range(0, args.steps, args.chunk):
                states, metrics = fit(states, actor, keys, weights, jnp.int32(step))
                v = np.asarray(metrics)
                assert np.isfinite(v).all()
                if step == 0:
                    for i in range(0, len(trials), len(args.arms)):
                        # Task costs must match. Only arms with the same teacher share targets.
                        first = v[i : i + len(args.arms), 0]
                        np.testing.assert_allclose(first[:, 0], first[0, 0], atol=2e-5)
                        canonical = first[np.array(args.arms) != "temporal"]
                        if len(canonical):
                            np.testing.assert_allclose(
                                canonical, np.tile(canonical[0], (len(canonical), 1)), atol=2e-5
                            )
                elapsed = round(time.monotonic() - start, 2)
                print(
                    step + args.chunk,
                    elapsed,
                    "loss",
                    v.mean(1)[:, 0],
                    "MiB",
                    round(
                        (jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0) / 2**20
                    ),
                )
                f.write(
                    json.dumps(
                        dict(
                            step=step + args.chunk,
                            elapsed=elapsed,
                            means=dict(zip(labels, v.mean(1).tolist())),
                        )
                    )
                    + "\n"
                )
                f.flush()
        for i, label in enumerate(labels):
            policy.save(args.out / (label + ".npz"), jax.tree.map(lambda x: x[i], states[2]))
    episodes = {}
    for name in ["raw", *labels]:
        p = (
            actor
            if name == "raw"
            else policy.load_policy((args.models or args.out) / (name + ".npz"))
        )
        counts = []
        for i, shape in enumerate(geo.SHAPES):
            parts = [
                evaluate(p, jax.random.key(args.map + j), jnp.int32(i))
                for j in range(args.eval_batches)
            ]
            ok, margin, valid = [np.concatenate(v) for v in zip(*parts, strict=True)]
            assert valid.all()
            episodes[shape + "-" + name + "-ok"] = ok
            episodes[shape + "-" + name + "-margin"] = margin
            counts.append(int(ok.sum()))
        print(name, counts, round(time.monotonic() - start, 1))
        np.savez_compressed(args.out / "episodes.npz", **episodes)


if __name__ == "__main__":
    main()
