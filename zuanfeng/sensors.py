"""Paired sensitivity of an RGB controller to imperfect roll and pitch measurements."""

import argparse
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import physics as ph
from . import policy, task, vision

# Per-episode bias bound and independent per-frame Gaussian std, in degrees.
CASES = {
    "ideal": (0.0, 0.0),
    "small_noise": (0.0, 0.1),
    "noise": (0.0, 0.3),
    "bias": (0.5, 0.0),
    "both": (0.5, 0.3),
    "zero_angles": (0.0, 0.0),
}


def check(checkpoint: Path, seed: int, batches: int, batch: int) -> dict:
    """Perturb the actor's measurements only. The native inner loop is unchanged."""
    kind, params = policy.load_policy(checkpoint)
    if kind != "rgb":
        raise ValueError("Requires an RGB checkpoint")

    @jax.jit
    def assess(params, key, bias_deg, noise_deg, missing):
        scene = task.sample(key, batch)
        bias_key, noise_key = jax.random.split(jax.random.fold_in(key, 1234))
        bias = jax.random.uniform(bias_key, (batch, 2), minval=-1.0, maxval=1.0)
        noise = jax.random.normal(noise_key, (task.N, batch, 2))
        error = jnp.deg2rad(bias_deg * bias + noise_deg * noise)
        prev = jnp.broadcast_to(ph.NEUTRAL, (batch, 4))
        init = scene.initial, prev, policy.empty_history(params, batch)

        def step(carry, i):
            x, last, history = carry
            rgb = vision.render(
                x[:, :3], ph.rotation(x), scene.roll, scene.half, scene.sensor_keys[i]
            )
            rp = jnp.where(missing, 0.0, ph.angles(x) + error[i])
            action, memory = policy.visual_step(params, rgb, rp, last, history)
            y, ticks = ph.step(x, last, action, scene.disturbances[i])
            return (y, action, memory), ticks

        ticks = jax.lax.scan(step, init, jnp.arange(task.N))[1]
        info = task.assess(ticks, scene)
        return jnp.stack([info["success"], info["collision"], ~info["valid"]]).sum(1)

    rows = []
    for case, (bound, sigma) in CASES.items():
        counts = [
            assess(
                params,
                jax.random.fold_in(jax.random.key(seed), i),
                bound,
                sigma,
                case == "zero_angles",
            )
            for i in range(batches)
        ]
        success, collision, invalid = np.sum(counts, axis=0).tolist()
        rows.append(
            dict(
                case=case,
                bias_bound_deg=bound,
                noise_std_deg=sigma,
                success=success,
                collision=collision,
                nonfinite=invalid,
                success_rate=success / (batches * batch),
            )
        )
    return dict(
        checkpoint=str(checkpoint),
        sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        device=jax.devices()[0].device_kind,
        seed=seed,
        batch=batch,
        episodes=batches * batch,
        results=rows,
    )


def main() -> None:
    """Run a fixed bank of standard flights at several attitude error levels."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batches", type=int, default=16)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--seed", type=int, default=851027)
    args = parser.parse_args()
    if min(args.batch, args.batches) < 1:
        parser.error("positive batch sizes and counts required")
    report = json.dumps(check(args.checkpoint, args.seed, args.batches, args.batch), indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
