"""Causality probes on pilot data only, independent of the held-out flight outcomes."""

import argparse
import json
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from gap_jepa import actor, ensemble
from zuanfeng import physics as ph
from zuanfeng import policy, task

from . import cem, shapes, shapes_timing, sim
from .sealed2_report import BASE, METHODS, NEW, SEEDS, VOTE, digest, files

N = 16
CUT = 8
type State = tuple[Array, Array]


@partial(jax.jit, static_argnames=("mode",))
def replay(p: policy.Params, rgb: Array, rp: Array, *, mode: str) -> Array:
    """No ground truth or label arguments enter the single-frame controller."""

    def body(state: State, i: Array) -> tuple[State, Array]:
        if mode == "cem":
            key = jax.random.fold_in(jax.random.key(3871), i)
            u, new = cem.step(p, rgb[i], rp[i], state, i, key)
        else:
            u, new = (ensemble if mode == "vote" else actor).step(p, rgb[i], rp[i], state)
        return new, u

    h = (len(SEEDS), N, 64) if mode == "vote" else (N, 64)
    init = (jnp.broadcast_to(ph.NEUTRAL, (N, 4)), jnp.zeros(h))
    return jax.lax.scan(body, init, jnp.arange(task.N))[1]


@partial(jax.jit, static_argnames=("mode",))
def rerun(p: policy.Params, plans: dict[str, Array], *, mode: str) -> Array:
    """Return the simulated physical states for a poisoned-label check."""
    key = jax.random.key(4305)
    if mode == "vote":
        return ensemble.fly(p, key, plans, 0.25)["clearance"]
    return shapes.fly(p, key, plans, size=N, mode=mode, domain=0.25, record_states=True)["states"]


def probe(p: policy.Params, frames: Array, rp: Array, mode: str, clean: dict, poison: dict) -> dict:
    """Perturb the future, other batch members, then all unused reference labels."""
    normal = np.asarray(replay(p, frames, rp, mode=mode))
    blackout = np.asarray(replay(p, frames.at[CUT:].set(0.0), rp, mode=mode))
    neighbor = np.asarray(replay(p, frames.at[:, 1:].set(0.0), rp.at[:, 1:].set(0.0), mode=mode))
    baseline = np.asarray(rerun(p, clean, mode=mode))
    poisoned = np.asarray(rerun(p, poison, mode=mode))
    if not np.isfinite(baseline).all() or not np.isfinite(normal).all():
        raise ValueError("Invalid pilot replay")
    np.testing.assert_array_equal(normal[:CUT], blackout[:CUT])
    np.testing.assert_array_equal(normal[:, 0], neighbor[:, 0])
    np.testing.assert_array_equal(baseline, poisoned)
    effect = np.linalg.norm(normal[CUT:, :, :2] - blackout[CUT:, :, :2], axis=-1)
    if not effect.max() > 1.0e-4:
        raise ValueError("No response to a camera blackout")
    return dict(
        prefix_max=float(np.max(abs(normal[:CUT] - blackout[:CUT]))),
        neighbor_max=float(np.max(abs(normal[:, 0] - neighbor[:, 0]))),
        poison_max=float(np.max(abs(baseline - poisoned))),
        blackout_rp_rms=float(np.sqrt((effect**2).mean())),
    )


def main() -> None:
    """Audit training seeds and ensembles without touching any final scene."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("outputs"))
    parser.add_argument("--group", choices=("base", "new", "all"), default="all")
    parser.add_argument("--methods", nargs="+", choices=tuple(METHODS))
    args = parser.parse_args()
    choose = args.methods or {"base": BASE, "new": NEW, "all": METHODS}[args.group]
    dest = args.data / "shapes/sealed2"
    dest.mkdir(parents=True, exist_ok=True)
    clean = jax.tree.map(jnp.asarray, sim.load_plans(args.data / "shapes/pilot.npz", N))
    poison = dict(clean)
    for k in ("pos", "vel"):
        poison[k] = clean[k].at[:, 1:].set(jnp.nan)
    for k in ("thrust", "quat_xyzw"):
        poison[k] = jnp.full_like(clean[k], jnp.nan)
    stream = shapes_timing.stream(N)
    rgb = jnp.stack([x[0] for x in stream])
    rp = jnp.stack([x[1] for x in stream])
    for name in choose:
        paths = files(args.data, name)
        hashes = [digest(p) for p in paths]
        records = {}
        mode = "cem" if name == "wm-cem" else "gap"
        for seed, path in zip(SEEDS, paths, strict=True):
            p = (cem if mode == "cem" else actor).load(path)
            records[str(seed)] = probe(p, rgb, rp, mode, clean, poison)
        if name in VOTE:
            records["vote"] = probe(ensemble.load(paths), rgb, rp, "vote", clean, poison)
        result = dict(records=records, sha256=hashes, frames=task.N, cut=CUT, batch=N)
        (dest / f"{name}-audit.json").write_text(json.dumps(result, allow_nan=False) + "\n")
        print("Causal checks complete", name, flush=True)


if __name__ == "__main__":
    main()
