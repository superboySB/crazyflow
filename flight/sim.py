"""Collect expert demonstrations and score policies in the same 150 Hz plant."""

import argparse
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from zuanfeng import bundle, policy, task, vision
from zuanfeng import physics as ph

from . import camera


def polygon_outline(
    v: jax.Array, size: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute boundary normals, LED centers and an edge mask for padded polygons."""
    # The padded rows repeat vertex 0. Only the last valid edge closes the polygon.
    index = jnp.arange(v.shape[1])[None, :]
    active = index < size[:, None]
    e = jnp.roll(v, -1, axis=1) - v
    n = jnp.stack((e[..., 1], -e[..., 0]), -1)
    n /= jnp.maximum(jnp.linalg.norm(n, axis=-1, keepdims=True), 1e-7)
    prev = n[jnp.arange(len(v))[:, None], (index - 1) % size[:, None]]
    scale = 0.5 * vision.LED_WIDTH / (1 + (n * prev).sum(-1, keepdims=True))
    led = v + scale * (n + prev)
    led = jnp.where(active[..., None], led, led[:, :1])
    return v, n, led, active


def setup(
    key: jax.Array, size: int, plans: dict[str, jax.Array] | None, domain: float
) -> tuple[task.Scene, tuple[jax.Array, jax.Array, jax.Array, jax.Array], jax.Array]:
    """Sample scenes or use plan geometry and initial conditions for the batch."""
    if plans is None:
        kinds = jax.random.randint(jax.random.fold_in(key, 21), (size,), 0, 6)
        height = jax.random.choice(
            jax.random.fold_in(key, 22), jnp.array([0.055, 0.075, 0.095]), (size,)
        )
        s = task.sample(key, size, domain=domain, height=height)
        return s, camera.outlines(s.half, kinds), kinds
    s = task.sample(key, size, domain=domain, roll=0.0)
    x = s.initial.at[:, :3].set(plans["pos"][:, 0]).at[:, 7:10].set(plans["vel"][:, 0])
    return (
        s._replace(initial=x),
        polygon_outline(plans["vertices"], plans["nverts"]),
        plans["nverts"],
    )


def track(plans: dict[str, jax.Array], x: jax.Array, i: jax.Array) -> jax.Array:
    """Preview feedforward and PD corrections in world coordinates for the teacher."""
    rp = ph.angles(
        jnp.concatenate((plans["pos"][:, i], plans["quat_xyzw"][:, jnp.minimum(32, i + 3)]), -1)
    )
    delta = 20 * (plans["pos"][:, i] - x[:, :3]) + 7 * (plans["vel"][:, i] - x[:, 7:10])
    rp += jnp.stack((-delta[:, 1], delta[:, 0]), -1) / 9.81
    throttle = (plans["thrust"][:, i + 1] + ph.MASS * delta[:, 2]) / ph.MAX_THRUST
    return jnp.concatenate(
        (rp.clip(-0.87, 0.87), jnp.zeros_like(throttle[:, None]), throttle[:, None].clip(0, 1)), -1
    )


def fly(
    params: policy.Params,
    key: jax.Array,
    plans: dict[str, jax.Array] | None,
    *,
    size: int,
    mode: str,
    domain: float,
    pictures: bool = False,
    pixels: bool = False,
) -> dict[str, jax.Array]:
    """Simulate closed-loop flights and return per-flight scores and optional recordings."""
    s, outline, kinds = setup(key, size, plans, domain)
    teacher = mode in ("teacher", "raw")

    def step(
        carry: tuple[jax.Array, jax.Array, jax.Array], i: jax.Array
    ) -> tuple[tuple[jax.Array, jax.Array, jax.Array], tuple[jax.Array, dict[str, jax.Array]]]:
        x, prev, history = carry
        r = ph.rotation(x)
        rgb = camera.render_led(x[:, :3], r, s.roll, outline[2], s.sensor_keys[i], outline[3])
        obs = policy._inputs(vision.features(rgb), ph.angles(x), prev)
        if mode == "teacher" and plans is not None:
            u = track(plans, x, i)
        elif teacher:
            # Collect with the original expert using its calibrated 55 mm rectangle.
            inp = obs
            if mode == "teacher":
                canonical = vision.render(
                    x[:, :3], r, s.roll, s.half.at[:, 1].set(task.HEIGHT / 2), s.sensor_keys[i]
                )
                inp = obs.at[:, :8].set(vision.features(canonical))
            u, history = policy._act(params, inp, history)
        elif mode == "straight":
            u = prev
        else:
            from .actor import predict

            if "image.weight" in params:
                obs = jnp.concatenate((obs, camera.thumbnail(rgb).reshape(size, -1) / 255), -1)
            u, history = predict(params, obs, history, mode)
        y, ticks = ph.step(x, prev, u, s.disturbances[i])
        row = dict(x=obs, action=u, label=x[:, 1:3])
        if pixels:
            row["thumb"] = camera.thumbnail(rgb)
        if pictures:
            row["rgb"] = (255 * rgb).round().astype(jnp.uint8)
        return (y, u, history), (ticks, row)

    h = policy.empty_history(params, size) if teacher else jnp.zeros((size, 64))
    start = (s.initial, jnp.broadcast_to(ph.NEUTRAL, (size, 4)), h)
    ticks, demo = jax.lax.scan(step, start, jnp.arange(task.N))[1]
    states = ticks.reshape(-1, size, 17)
    overlap, distance = camera.boundary(states, s.roll, outline)
    margin = jnp.where(overlap, distance, jnp.inf).min(0)
    grounded = (states[..., 2] <= -1.5 + jnp.abs(ph.rotation(states)[..., 2, :]) @ task.BOX).any(0)
    passed = overlap.any(0) & (states[-1, :, 0] > 0.25)
    valid = jnp.isfinite(states).all((0, 2))
    ok = passed & (margin > 0) & ~grounded & valid
    rows = dict(
        success=ok,
        clearance=margin,
        passed=passed,
        grounded=grounded,
        valid=valid,
        kind=kinds,
        height=s.half[:, 1] * 2 if plans is None else jnp.zeros(size),
    )
    if mode == "teacher" or pictures:
        rows.update(jax.tree.map(lambda a: a.swapaxes(0, 1), demo))
    return rows


def load_plans(path: str | Path | None, count: int) -> dict[str, np.ndarray] | None:
    """Read the first requested trajectories and verify the 40 ms sampling period."""
    if not path:
        return None
    with np.load(path) as f:
        assert abs(f["dt"] - 0.04) < 1e-6 and len(f["pos"]) >= count
        return {
            k: f[k][:count] for k in ("pos", "vel", "quat_xyzw", "thrust", "vertices", "nverts")
        }


def main(argv: list[str] | None = None) -> None:
    """Run paired batches with shared scene seeds and save each policy's results."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plans", type=Path)
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--domain", type=float)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pixels", action="store_true")
    p.add_argument("--pictures", action="store_true")
    p.add_argument(
        "--mode",
        choices=["teacher", "raw", "straight", "student", "blind", "zero"],
        default="teacher",
    )
    p.add_argument("weights", type=Path, nargs="*")
    args = p.parse_args(argv)
    if args.count % args.batch:
        p.error("count must be a multiple of batch")
    if bool(args.weights) != (args.mode in ("student", "blind", "zero")):
        p.error("only student, blind and zero require weights")
    args.out.mkdir(parents=True, exist_ok=True)
    plans = load_plans(args.plans, args.count)
    domain = args.domain if args.domain is not None else (0.25 if plans else 1.0)
    run = jax.jit(
        partial(
            fly,
            mode=args.mode,
            size=args.batch,
            domain=domain,
            pictures=args.pictures,
            pixels=args.pixels,
        )
    )
    print(jax.devices(), args, flush=True)
    for path in args.weights or [None]:
        if path:
            from .actor import load

            params = load(path)
        else:
            params = jax.tree.map(jnp.asarray, bundle.extract("assets/comparison.npz", 0))
        rows = []
        for i in range(0, args.count, args.batch):
            chunk = jax.tree.map(lambda a: a[i : i + args.batch], plans)
            key = jax.random.fold_in(jax.random.key(args.seed), i)
            rows.append(jax.device_get(run(params, key, chunk)))
        data = jax.tree.map(lambda *xs: np.concatenate(xs), *rows)
        out = args.out / (path.name if path else args.mode + ".npz")
        np.savez_compressed(out, **data)
        print(
            out,
            int(data["success"].sum()),
            "/",
            args.count,
            "median mm",
            1000 * np.median(data["clearance"]),
            "nonfinite",
            int((~data["valid"]).sum()),
            flush=True,
        )


if __name__ == "__main__":
    main()
