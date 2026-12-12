"""Collect fixed, pre-event demos from the published balloon policy."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import jax
import numpy as np

from crazyflow.balloon.model import sample_batch
from crazyflow.balloon.policy import apply_policy, load_checkpoint
from crazyflow.balloon.rollout import rollout

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import score  # noqa: E402


def main() -> None:
    """Save only deployable observations and commands, plus episode lengths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    path = Path("examples/balloon/policy.npz")
    policy, cfg, _ = load_checkpoint(path)

    @jax.jit
    def collect(key: jax.Array) -> tuple[dict, dict]:
        reset, noise = jax.random.split(key)
        batch = sample_batch(reset, cfg, 256, "noisy")
        return batch, rollout(policy, batch, cfg, noise)

    @jax.jit
    def replay(x: jax.Array) -> jax.Array:
        return jax.lax.map(lambda u: apply_policy(policy, u), x)

    shards = []
    for seed in range(8410, 8418):
        batch, flight = jax.device_get(collect(jax.random.key(seed)))
        records = score(batch, flight, cfg)
        obs, actions = flight["observations"], flight["actions"]
        np.testing.assert_array_equal(obs[1:, :, 53:57], actions[:-1])
        error = float(np.max(np.abs(np.asarray(replay(obs)) - actions)))
        assert error < 2e-3, error
        lengths = np.array(
            [min(cfg.steps, int(np.ceil(r["event_time_s"] / cfg.dt))) for r in records]
        )
        mask = np.arange(cfg.steps)[:, None] < lengths[None]
        saved = {
            "observations": np.swapaxes(np.where(mask[..., None], obs, 0), 0, 1).copy(),
            "actions": np.swapaxes(np.where(mask[..., None], actions, 0), 0, 1).copy(),
            "lengths": lengths,
        }
        np.savez(args.output / f"{seed}.npz", **saved)
        info = {
            "seed": seed,
            "replay_max_abs": error,
            "n": len(records),
            "frames": int(lengths.sum()),
            "success": sum(r["success"] for r in records),
            "sha256": hashlib.sha256(b"".join(v.tobytes() for v in saved.values())).hexdigest(),
        }
        print(info, flush=True)
        shards.append(info)
    (args.output / "manifest.json").write_text(
        json.dumps(
            {"teacher_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "shards": shards},
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
