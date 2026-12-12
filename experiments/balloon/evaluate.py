"""Fixed trajectories for probes. Independent closed-loop trials for contact rates."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import TYPE_CHECKING

import jax
import numpy as np

from crazyflow.balloon.evaluate import summarize_trajectories
from crazyflow.balloon.model import sample_batch
from crazyflow.balloon.policy import apply_policy, load_checkpoint
from crazyflow.balloon.rollout import rollout

if TYPE_CHECKING:
    from crazyflow.balloon.config import Config
    from crazyflow.balloon.model import Batch
    from crazyflow.balloon.policy import PolicyParams


def score(batch: dict, flight: dict, cfg: Config) -> list[dict]:
    """Reuse the original substep scorer and retain all trials."""
    return summarize_trajectories(
        flight["substep_states"],
        batch["target"],
        batch["radius"],
        dt=cfg.dt / cfg.substeps,
        target_velocities=batch["target_velocity"],
        drone_radius=cfg.drone_radius,
        collision_offset=cfg.collision_offset,
        min_altitude=cfg.min_altitude,
        max_range=cfg.max_range,
        max_impact_speed=cfg.max_impact_speed,
        visible=flight["bbox"][..., 4] > 0.5,
        visibility_dt=cfg.dt,
        tracking_timeout=cfg.max_unseen_seconds,
    )["per_episode"]


def probe_data(batch: dict, flight: dict, cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    """Use only observations before first event, excluding the first four ticks."""
    records = score(batch, flight, cfg)
    stop = np.array([r["event_time_s"] for r in records])
    t = np.arange(cfg.steps)[:, None] * cfg.dt
    keep = (t >= (cfg.history - 1) * cfg.dt) & (t < stop[None])
    state = flight["states"][:-1]
    rel_p = flight["target_positions"][:-1] - state[..., :3]
    rel_v = batch["target_velocity"][None] - state[..., 6:9]
    # Verify that the mailbox history corresponds to preceding issued commands.
    np.testing.assert_allclose(flight["observations"][1:, :, 53:57], flight["actions"][:-1])
    return flight["observations"][keep], np.concatenate((rel_p[keep], rel_v[keep]), axis=-1)


def probe(params: PolicyParams, datasets: list[tuple[np.ndarray, np.ndarray]]) -> dict:
    """Fit a ridge probe for relative position and velocity on fixed trajectories."""
    (x, y), (xt, yt) = datasets
    h, test = [np.asarray(apply_policy(params[:-1], z), dtype=float) for z in (x, xt)]
    y, yt = y.astype(float), yt.astype(float)
    # SADL's relative excitation diagnostic, computed on held-out frames.
    dim = test.shape[1]
    covariance = np.cov(test, rowvar=False, ddof=0)
    relative = covariance / max(np.mean(test**2), 1e-6)
    capacity = np.linalg.slogdet(np.eye(dim) + 9 * relative)[1] / (dim * np.log(10))
    mean, scale = h.mean(axis=0), np.maximum(h.std(axis=0), 1e-6)
    h, test = (h - mean) / scale, (test - mean) / scale
    weights = np.linalg.solve(h.T @ h + np.eye(dim), h.T @ (y - y.mean(axis=0)))
    estimate = test @ weights + y.mean(axis=0)
    r2 = 1 - np.mean((estimate - yt) ** 2, axis=0) / yt.var(axis=0)
    return {
        "excitation": float(capacity),
        "axis_r2": r2.tolist(),
        "position_r2": float(r2[:3].mean()),
        "velocity_r2": float(r2[3:].mean()),
    }


def main() -> None:
    """Score every checkpoint on paired scenes and save per-episode outcomes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=256)
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=[6901, 6902])
    parser.add_argument("--probe-seeds", type=int, nargs=2, default=[6903, 6904])
    args = parser.parse_args()
    if set(args.eval_seeds) & set(args.probe_seeds) or len(set(args.probe_seeds)) != 2:
        parser.error("Probe fit/test and evaluation scenes must be disjoint")
    if args.episodes < 1 or len(set(args.eval_seeds)) != len(args.eval_seeds):
        parser.error("Expected a positive episode count and distinct evaluation seeds")
    args.output.mkdir(parents=True, exist_ok=False)
    teacher = Path("examples/balloon/policy.npz")
    policies = [teacher, *sorted(args.checkpoints.glob("*.npz"))]
    if len(policies) < 3:
        raise ValueError("Expected paired checkpoints")
    reference, cfg, _ = load_checkpoint(teacher)

    @jax.jit
    def simulate(params: PolicyParams, rng: jax.Array) -> tuple[Batch, dict]:
        reset, noise = jax.random.split(rng)
        batch = sample_batch(reset, cfg, args.episodes, "noisy")
        return batch, rollout(params, batch, cfg, noise)

    def fly(params: PolicyParams, seed: int) -> tuple[dict, dict]:
        return jax.device_get(simulate(params, jax.random.key(seed)))

    datasets = [probe_data(*fly(reference, seed), cfg) for seed in args.probe_seeds]
    result = {
        "probe_seeds": args.probe_seeds,
        "probe_frames": [len(x) for x, _ in datasets],
        "eval_seeds": args.eval_seeds,
        "batch": args.episodes,
        "policies": {},
        "paired": {},
    }
    print("Probe frames", result["probe_frames"], flush=True)
    hits = {}
    with (args.output / "episodes.csv").open("w") as file:
        log = csv.writer(file)
        log.writerow(["policy", "eval_seed", "episode", "moving", "outcome", "time_s"])
        for path in policies:
            params, local_cfg, meta = load_checkpoint(path)
            if local_cfg.to_dict() != cfg.to_dict():
                raise ValueError(f"Task mismatch: {path}")
            records = []
            for seed in args.eval_seeds:
                trials = score(*fly(params, seed), cfg)
                for trial in trials:
                    log.writerow(
                        [
                            path.stem,
                            seed,
                            trial["episode"],
                            int(trial["target_speed_m_s"] > 0),
                            trial["outcome"],
                            round(trial["event_time_s"], 6),
                        ]
                    )
                records.extend(trials)
                file.flush()
            success = np.array([r["success"] for r in records])
            moving = np.array([r["target_speed_m_s"] > 0 for r in records])
            hits[path.stem] = success
            metrics = {
                "train_seed": meta["seed"],
                "iteration": meta["iterations"],
                "hits": int(success.sum()),
                "n": len(records),
                "moving_hits": int(success[moving].sum()),
                "moving_n": int(moving.sum()),
                "too_fast": sum(r["outcome"] == "too_fast_contact" for r in records),
                **probe(params, datasets),
            }
            result["policies"][path.stem] = metrics
            print(path.stem, metrics, flush=True)
    for name, base in hits.items():
        if name.endswith("-base"):
            seed = name.removesuffix("-base")
            aux = hits[seed + "-jepa"]
            result["paired"][seed] = {
                "jepa_only": int((aux & ~base).sum()),
                "base_only": int((base & ~aux).sum()),
                "delta_pp": float(100 * (aux.mean() - base.mean())),
            }
    (args.output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
