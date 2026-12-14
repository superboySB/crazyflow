"""Collect pre-event teacher sequences and score native 500 Hz contact events."""

from collections.abc import Callable

import jax
import numpy as np
from crazyflow.balloon.config import Config
from crazyflow.balloon.evaluate import summarize_trajectories
from crazyflow.balloon.model import Batch, sample_batch
from crazyflow.balloon.policy import PolicyParams, load_checkpoint
from crazyflow.balloon.rollout import rollout


def score(batch: Batch, flight: dict, cfg: Config) -> list[dict]:
    """Return one event record per trial using the original contact detector."""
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


def make_flight(cfg: Config) -> Callable:
    """Build a rollout for 256 parallel noisy trajectories."""

    @jax.jit
    def fly(params: PolicyParams | dict, key: jax.Array) -> tuple[Batch, dict]:
        reset, noise = jax.random.split(key)
        batch = sample_batch(reset, cfg, 256, "noisy")
        flight = rollout(params, batch, cfg, noise)
        return batch, {
            k: flight[k]
            for k in (
                "substep_states",
                "bbox",
                "states",
                "target_positions",
                "observations",
                "actions",
            )
        }

    return fly


def collect() -> None:
    """Record training and probe trajectories with pre-event transition masks."""
    policy, cfg, _ = load_checkpoint("examples/balloon/policy.npz")
    fly = make_flight(cfg)
    for split, seeds in [("train", range(8410, 8418)), ("probe", [8420, 8421])]:
        shards = []
        for seed in seeds:
            b, f = jax.device_get(fly(policy, jax.random.key(seed)))
            records = score(b, f, cfg)
            stop = np.array([r["event_time_s"] for r in records])
            # done[t] excludes the transition ending at or beyond the first event.
            done = (np.arange(cfg.steps)[:, None] + 1) * cfg.dt >= stop[None]
            x, u = f["observations"], f["actions"]
            np.testing.assert_array_equal(x[1:, :, 53:57], u[:-1])
            rel_p = f["target_positions"][1:] - f["states"][1:, :, :3]
            rel_v = b["target_velocity"][None] - f["states"][1:, :, 6:9]
            shards.append(
                {"x": x, "u": u, "done": done, "labels": np.concatenate((rel_p, rel_v), -1)}
            )
            print(split, seed, x.shape, "valid", (~done[:-1]).sum())
        data = {k: np.concatenate([q[k] for q in shards], 1) for k in shards[0]}
        assert all(np.isfinite(x).all() for x in data.values())
        np.savez(f"/data/balloon-{split}.npz", **data)


if __name__ == "__main__":
    print(jax.__version__, jax.devices())
    collect()
