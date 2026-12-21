"""Test action-conditioned changes on fresh pilot rollouts, including a shuffle control."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from flight import camera, sim
from zuanfeng import physics as ph
from zuanfeng import policy, task

from . import actor
from .train import alignment, delta, load_plans


@jax.jit
def measure(
    p: policy.Params,
    key: Array,
    plans: dict[str, Array],
    core: tuple[Array, Array] | None = None,
    domain: float = 0.25,
) -> Array:
    """Average valid causal transitions at the policy's own states, no future frames as inputs."""
    b = len(plans["pos"])
    s, o, _ = sim.setup(key, b, plans, domain)

    def step(
        c: tuple[Array, Array, Array], i: Array
    ) -> tuple[tuple[Array, Array, Array], tuple[Array, Array, Array]]:
        x, prev, h = c
        rgb = camera.render_led(
            x[:, :3],
            ph.rotation(x),
            s.roll,
            o[2],
            s.sensor_keys[i],
            o[3],
            plans.get("disc"),
            plans.get("to_gate"),
        )
        u, (_, h) = actor.step(p, rgb, ph.angles(x), (prev, h))
        x, _ = ph.step(x, prev, u, s.disturbances[i])
        return (x, u, h), (u, h, c[0])

    start = (s.initial, jnp.broadcast_to(ph.NEUTRAL, (b, 4)), jnp.zeros((b, 64)))
    u, h, states = jax.lax.scan(step, start, jnp.arange(task.N))[1]

    if "to_gate" in plans:
        states = states.at[..., :3].set((plans["to_gate"] @ states[..., :3, None])[..., 0])
    if "disc" in plans:
        states = states.at[..., 1:3].add(-plans["safe_center"])

    def metrics(n: int) -> Array:
        values = alignment(p, h[:n], u[:n])[1]
        if "forward.motion_in" in p:
            from . import motion

            z = delta(p, h[:n])[0]
            actual = motion.loss(p, z, u[:n], states[:n])[1]
            shifted = motion.loss(p, z, jnp.roll(u[:n], 1, axis=1), states[:n])[1]
            values = jnp.concatenate((values, actual, shifted))
        if "forward.frame_in" in p:
            from . import clearance

            if core is None:
                raise ValueError("Clearance probe requires a curriculum pilot with core polygons")
            z = delta(p, h[:n])[0]
            v, _, _, mask = outline = sim.polygon_outline(*core)
            margin = camera.boundary(states[:n], s.roll, outline)[1]
            actual = clearance.loss(p, z, u[:n], states[:n], margin, v, mask)[1]
            shifted = clearance.loss(p, z, jnp.roll(u[:n], 1, axis=1), states[:n], margin, v, mask)[
                1
            ]
            values = jnp.concatenate((values, actual, shifted))
        if "forward.origin" in p:
            from . import intercept

            if core is None:
                raise ValueError("Intercept probe requires a rectangular training core")
            extra = intercept.loss(p, *delta(p, h[:n]), u[:n], states[:n], core[0])[1]
            values = jnp.concatenate((values, extra))
        return values

    return jnp.stack([metrics(n) for n in (15, 32)])


def parameters(path: Path) -> policy.Params:
    """Accept a trainer checkpoint or the two adjacent release files."""
    with np.load(path) as f:
        p = {k: jnp.asarray(f[k]) for k in f if not k.startswith("check_")}
    if "forward.in" not in p:
        with np.load(path.with_name(path.stem + "-predictor.npz")) as f:
            for k in f:
                p[k] = jnp.asarray(f[k])
    return p


def main() -> None:
    """Evaluate each selected model on the validation split used only for checkpoint choice."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", type=Path, default=Path("outputs/shapes/pilot.npz"))
    p.add_argument("--domain", type=float, default=0.25)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("models", nargs="+", type=Path)
    args = p.parse_args()
    plans, core = load_plans(args.pilot)
    if len(plans["pos"]) % 256 or not len(plans["pos"]):
        raise ValueError("Need complete batches of 256 frames")
    result = {}
    for model in args.models:
        params = parameters(model)
        means = []
        for i in range(0, len(plans["pos"]), 256):
            key = jax.random.fold_in(jax.random.key(402), i)
            batch = jax.tree.map(lambda x: x[i : i + 256], (plans, core))
            means.append(measure(params, key, *batch, domain=args.domain))
        metric_names = ("cos", "cka", "mse", "shifted_mse", "copy_mse")
        if "forward.motion_in" in params:
            metric_names += ("multi_mse", "multi_pose", "multi_shifted_mse", "multi_shifted_pose")
        if "forward.frame_in" in params:
            metric_names += (
                "chunk_mse",
                "state",
                "geometry",
                "chunk_shifted_mse",
                "shifted_state",
                "shifted_geometry",
            )
        if "forward.origin" in params:
            metric_names += (
                "future",
                "current",
                "tangent",
                "physical_change",
                "latent_change",
                "shuffled_physical",
                "shuffled_latent",
            )
        scores = np.mean(np.stack(means), axis=0)
        result[model.name] = {
            tag: dict(zip(metric_names, v.tolist(), strict=True))
            for tag, v in zip(("approach", "full"), scores, strict=True)
        }
        print(model.name, result[model.name], flush=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
