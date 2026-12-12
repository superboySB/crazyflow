"""Replace each action head with a fresh, identical ridge fit to a common teacher."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from evaluate import score

from crazyflow.balloon.model import sample_batch
from crazyflow.balloon.policy import apply_policy, load_checkpoint, save_checkpoint
from crazyflow.balloon.rollout import rollout

if TYPE_CHECKING:
    from crazyflow.balloon.model import Batch
    from crazyflow.balloon.policy import PolicyParams


def refit(actor: PolicyParams, x: np.ndarray, target: np.ndarray) -> PolicyParams:
    """Fit atanh of teacher action, then fold the centering and scale into the head."""
    z = np.asarray(apply_policy(actor[:-1], x), dtype=float)
    mean = z.mean(axis=0)
    scale = np.maximum(z.std(axis=0), 1e-6)
    h = (z - mean) / scale
    weights = np.linalg.solve(h.T @ h + np.eye(h.shape[1]), h.T @ (target - target.mean(axis=0)))
    weights = weights / scale[:, None]
    bias = target.mean(axis=0) - mean @ weights
    return [
        *actor[:-1],
        {"w": jnp.asarray(weights, dtype=jnp.float32), "b": jnp.asarray(bias, dtype=jnp.float32)},
    ]


def main() -> None:
    """Check control transfer after replacing the action heads."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--fit-only",
        action="store_true",
        help="Save readout policies and stop before accessing test or evaluation data",
    )
    parser.add_argument("--fit-seed", type=int, default=6907)
    parser.add_argument("--test-seed", type=int, default=6908)
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=[6905, 6906])
    args = parser.parse_args()
    if len(set([args.fit_seed, args.test_seed, *args.eval_seeds])) != len(args.eval_seeds) + 2:
        parser.error("Expected distinct fit, test and evaluation seeds")
    args.output.mkdir(parents=True, exist_ok=False)
    teacher, cfg, _ = load_checkpoint("examples/balloon/policy.npz")

    @jax.jit
    def simulate(params: PolicyParams, rng: jax.Array) -> tuple[Batch, dict]:
        reset, noise = jax.random.split(rng)
        batch = sample_batch(reset, cfg, 256, "noisy")
        return batch, rollout(params, batch, cfg, noise)

    def fly(actor: PolicyParams, seed: int) -> tuple[dict, dict]:
        return jax.device_get(simulate(actor, jax.random.key(seed)))

    def demonstrations(seed: int) -> np.ndarray:
        # Use the scorer only to discard post-terminal observations. No state labels.
        batch, flight = fly(teacher, seed)
        stop = np.asarray([r["event_time_s"] for r in score(batch, flight, cfg)])
        t = np.arange(cfg.steps)[:, None] * cfg.dt
        keep = (t >= (cfg.history - 1) * cfg.dt) & (t < stop[None])
        obs = flight["observations"]
        np.testing.assert_allclose(obs[1:, :, 53:57], flight["actions"][:-1])
        return obs[keep]

    x = demonstrations(args.fit_seed)
    target = np.arctanh(
        np.clip(np.asarray(apply_policy(teacher, x), dtype=float), -0.999999, 0.999999)
    )
    saved = args.output / "policies"
    paths = sorted(args.checkpoints.glob("*.npz"))
    if not paths:
        raise ValueError("No input policies found")
    for path in paths:
        actor, local_cfg, meta = load_checkpoint(path)
        if local_cfg.to_dict() != cfg.to_dict():
            raise ValueError(f"Task mismatch in {path}")
        new_actor = refit(actor, x, target)
        save_checkpoint(
            saved / path.name,
            new_actor,
            cfg,
            {
                "seed": meta["seed"],
                "iterations": meta["iterations"],
                "jepa_weight": meta["jepa_weight"],
                "readout": {
                    "teacher": "examples/balloon/policy.npz",
                    "fit_seed": args.fit_seed,
                    "ridge": 1.0,
                },
            },
        )
        restored, _, _ = load_checkpoint(saved / path.name)
        for a, b in zip(jax.tree.leaves(actor[:-1]), jax.tree.leaves(restored[:-1]), strict=True):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(apply_policy(new_actor, x), apply_policy(restored, x))

    # No test or evaluation trajectory is available before all weights are saved.
    if args.fit_only:
        return
    xt = demonstrations(args.test_seed)
    a_ref = np.asarray(apply_policy(teacher, xt))
    result = {
        "fit_seed": args.fit_seed,
        "test_seed": args.test_seed,
        "eval_seeds": args.eval_seeds,
        "policies": {},
    }
    with (args.output / "episodes.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["name", "seed", "episode", "outcome"])
        for path in sorted(saved.glob("*.npz")):
            new_actor, _, _ = load_checkpoint(path)
            pred = np.asarray(apply_policy(new_actor, xt))
            records = []
            for seed in args.eval_seeds:
                trials = score(*fly(new_actor, seed), cfg)
                for trial in trials:
                    writer.writerow([path.stem, seed, trial["episode"], trial["outcome"]])
                records.extend(trials)
                f.flush()
            metrics = {
                "action_mse": float(np.mean((pred - a_ref) ** 2)),
                "hits": sum(r["success"] for r in records),
                "n": len(records),
            }
            result["policies"][path.stem] = metrics
            print(path.stem, metrics, flush=True)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
