"""Paired closed-loop evaluations of learned and freshly refitted heads."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import jax
import numpy as np
from student import load

from crazyflow.balloon.model import Batch, sample_batch
from crazyflow.balloon.policy import PolicyParams, apply_policy, load_checkpoint
from crazyflow.balloon.rollout import rollout

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import probe, probe_data, score  # noqa: E402
from readout import refit  # noqa: E402


def main() -> None:
    """Use disjoint teacher fit, probe test, and evaluation episodes."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policies", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--probe-seeds", type=int, nargs=2, default=[8420, 8421])
    p.add_argument("--eval-seeds", type=int, nargs="+", default=[8430, 8431])
    p.add_argument("--scenario", choices=["noisy", "perturbed"], default="noisy")
    p.add_argument("--include-teacher", action="store_true")
    p.add_argument("--arms", nargs="+", default=["bc", "wm", "sadl"])
    args = p.parse_args()
    seeds = args.probe_seeds + args.eval_seeds + list(range(8410, 8418))
    if len(seeds) != len(set(seeds)):
        p.error("Training, probes and evaluation seeds must be disjoint")
    args.output.mkdir(exist_ok=False, parents=True)
    teacher, cfg, _ = load_checkpoint("examples/balloon/policy.npz")

    @jax.jit
    def simulate(params: PolicyParams, key: jax.Array) -> tuple[Batch, dict]:
        reset, noise = jax.random.split(key)
        batch = sample_batch(reset, cfg, 256, args.scenario)
        return batch, rollout(params, batch, cfg, noise)

    def fly(params: PolicyParams, seed: int) -> tuple[dict, dict]:
        return jax.device_get(simulate(params, jax.random.key(seed)))

    def teacher_dataset(seed: int) -> tuple[np.ndarray, np.ndarray]:
        return probe_data(*fly(teacher, seed), cfg)

    fit = teacher_dataset(args.probe_seeds[0])
    target = np.arctanh(
        np.clip(np.asarray(apply_policy(teacher, fit[0]), dtype=float), -0.999999, 0.999999)
    )
    actors = {"teacher": teacher} if args.include_teacher else {}
    for arm in args.arms:
        actor, config, meta = load(args.policies / f"{args.seed}-{arm}.npz")
        if (
            config.to_dict() != cfg.to_dict()
            or meta["seed"] != args.seed
            or meta["auxiliary"] != arm
        ):
            raise ValueError("Student, teacher or experiment mismatch")
        actors[arm] = actor
        ridge = refit(actor, fit[0], target)
        path = args.output / f"{args.seed}-{arm}-ridge.npz"
        arrays = {
            f"{i}_{k}": np.asarray(val) for i, layer in enumerate(ridge) for k, val in layer.items()
        }
        np.savez_compressed(
            path,
            **arrays,
            metadata=np.array(
                json.dumps({**meta, "ridge": {"lambda": 1.0, "fit_seed": args.probe_seeds[0]}})
            ),
        )
        loaded, _, _ = load(path)
        for a, b in zip(jax.tree.leaves(actor[:-1]), jax.tree.leaves(loaded[:-1]), strict=True):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(apply_policy(ridge, fit[0]), apply_policy(loaded, fit[0]))
        actors[arm + "-ridge"] = loaded

    # The fitted heads are fully written before any probe test or evaluation scene is accessed.
    test = teacher_dataset(args.probe_seeds[1])
    teacher_actions = np.asarray(apply_policy(teacher, test[0]))
    result = {
        "seed": args.seed,
        "scenario": args.scenario,
        "probe_seeds": args.probe_seeds,
        "probe_frames": [len(fit[0]), len(test[0])],
        "eval_seeds": args.eval_seeds,
        "policies": {},
    }
    paired = {}
    with (args.output / "episodes.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["arm", "seed", "episode", "moving", "outcome", "time_s"])
        for arm, params in actors.items():
            trials = []
            for seed in args.eval_seeds:
                rows = score(*fly(params, seed), cfg)
                for r in rows:
                    writer.writerow(
                        [
                            arm,
                            seed,
                            r["episode"],
                            int(r["target_speed_m_s"] > 0),
                            r["outcome"],
                            round(r["event_time_s"], 6),
                        ]
                    )
                trials.extend(rows)
                f.flush()
            outcome = np.array([r["success"] for r in trials])
            moving = np.array([r["target_speed_m_s"] > 0 for r in trials])
            paired[arm] = outcome
            mse = np.mean((np.asarray(apply_policy(params, test[0])) - teacher_actions) ** 2)
            row = {
                "hits": int(outcome.sum()),
                "n": len(outcome),
                "moving_hits": int(outcome[moving].sum()),
                "moving_n": int(moving.sum()),
                "too_fast": sum(r["outcome"] == "too_fast_contact" for r in trials),
                "action_mse": float(mse),
                **probe(params, [fit, test]),
            }
            print(args.seed, arm, row["hits"], row["action_mse"], flush=True)
            result["policies"][arm] = row
    result["paired"] = {}
    for mode in ("", "-ridge"):
        for base, aux in [("bc", "wm"), ("wm", "sadl"), ("bc", "sadl"), ("intact", "intact_sadl")]:
            if base not in args.arms or aux not in args.arms:
                continue
            a, b = paired[base + mode], paired[aux + mode]
            result["paired"][f"{base}->{aux}{mode}"] = {
                "lost": int((a & ~b).sum()),
                "gained": int((b & ~a).sum()),
            }
    (args.output / "summary.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
