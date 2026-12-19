"""Evaluate fixed policies on independent maze apertures without exposing test scores."""

import argparse
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from gap_jepa import actor, ensemble
from zuanfeng import physics as ph
from zuanfeng import policy

from . import cem, sealed2, shapes, sim
from .sealed2_report import BASE, BATCH, DOMAINS, METHODS, NEW, SEEDS, VOTE, digest, files


def diagnose(
    states: Array, plans: dict[str, Array], center: Array, roll: Array
) -> dict[str, Array]:
    """Check two geometric counterfactuals *after* flying with only onboard observations."""
    outline = sim.polygon_outline(plans["vertices"], plans["nverts"])

    def hits(x: Array) -> Array:
        overlap, margin = shapes.boundary(x, jnp.zeros_like(roll), outline)
        return (overlap & (margin <= 0)).any(0)

    q = jnp.zeros((len(roll), 4)).at[:, 0].set(jnp.sin(roll / 2)).at[:, 3].set(jnp.cos(roll / 2))
    nearest = states[jnp.abs(states[..., 0]).argmin(0), jnp.arange(len(roll))]
    dy, dz = (nearest[:, 1:3] - center).T
    err = ph.angles(nearest)[:, 0] - roll
    return dict(
        centered_hit=hits(states.at[..., 1:3].set(center)),
        aligned_hit=hits(states.at[..., 3:7].set(q)),
        normal_error=jnp.abs(-jnp.sin(roll) * dy + jnp.cos(roll) * dz),
        side_error=jnp.abs(jnp.cos(roll) * dy + jnp.sin(roll) * dz),
        roll_error=jnp.abs(jnp.arctan2(jnp.sin(err), jnp.cos(err))),
    )


@partial(jax.jit, static_argnames=("mode",))
def fly(
    params: policy.Params,
    key: Array,
    plans: dict[str, Array],
    domain: float,
    center: Array,
    roll: Array,
    *,
    mode: str,
) -> dict[str, Array]:
    """Run unmodified actor and physics before accessing any diagnostic annotations."""
    if mode == "vote":
        return ensemble.fly(params, key, plans, domain)
    result = shapes.fly(
        params, key, plans, size=BATCH, mode=mode, domain=domain, telemetry=True, record_states=True
    )
    result.update(diagnose(result.pop("states"), plans, center, roll))
    return result


def main() -> None:
    """Write every paired row before allowing any aggregate comparisons."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("outputs"))
    p.add_argument("--group", choices=("base", "new", "all"), default="all")
    p.add_argument("--methods", nargs="+", choices=tuple(METHODS))
    args = p.parse_args()
    chosen = args.methods or {"base": BASE, "new": NEW, "all": METHODS}[args.group]
    dest = args.data / "shapes/sealed2"
    dest.mkdir(parents=True, exist_ok=True)
    path = args.data / "osjg/sealed2.npz"
    with np.load(path) as d:
        # No teacher arrays or annotation fields in the policy simulator.
        plans = {k: jnp.asarray(d[k]) for k in ("pos", "vel", "vertices", "nverts")}
        center, roll = jnp.asarray(d["safe_center"]), jnp.asarray(d["safe_roll"])
        ids = d["sample_id"]
        family = d["family"]
        if d["shape_seed"] != sealed2.SEED or plans["pos"].shape != (sealed2.N, 1, 3):
            raise ValueError("Wrong dataset")
    for name in chosen:
        paths = files(args.data, name)
        sha = [digest(path) for path in paths]
        jobs = [(k, [paths[i]], [sha[i]]) for i, k in enumerate(SEEDS)]
        if name in VOTE:
            jobs.append(("vote", paths, sha))
        for tag, inputs, hashes in jobs:
            mode = "vote" if tag == "vote" else "cem" if name == "wm-cem" else "gap"
            if mode == "vote":
                params = ensemble.load(inputs)
            elif mode == "cem":
                params = cem.load(inputs[0], 0.025)
            else:
                params = actor.load(inputs[0])
            for domain in DOMAINS:
                chunks = []
                for i in range(0, sealed2.N, BATCH):
                    key = jax.random.fold_in(jax.random.key(sealed2.ENVIRONMENT), i)
                    batch = jax.tree.map(lambda x: x[i : i + BATCH], plans)
                    chunks.append(
                        jax.device_get(
                            fly(
                                params,
                                key,
                                batch,
                                domain,
                                center[i : i + BATCH],
                                roll[i : i + BATCH],
                                mode=mode,
                            )
                        )
                    )
                data = jax.tree.map(lambda *xs: np.concatenate(xs), *chunks)
                np.savez_compressed(
                    dest / f"{name}-{tag}-{domain}.npz",
                    **data,
                    sha256=hashes,
                    sample_id=ids,
                    family=family,
                    seed=sealed2.ENVIRONMENT,
                    shape_seed=sealed2.SEED,
                    batch=BATCH,
                    domain=domain,
                )
        if sha != [digest(path) for path in paths]:
            raise ValueError("Controller changed during evaluation")
        print("Saved", name, len(jobs) * len(DOMAINS) * sealed2.N, flush=True)


if __name__ == "__main__":
    main()
