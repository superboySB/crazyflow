"""Distil from paired native FOVs at identical teacher poses, on triggered decisions 1..19."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from experiments.gap.followup import run
from experiments.gap.fov import study
from zuanfeng import physics, policy


@jax.jit
def replay(
    actor: policy.Params, full: jax.Array, crop: jax.Array, angles: jax.Array
) -> tuple[jax.Array, ...]:
    """Replay the full-view teacher and align its targets with cropped observations."""
    n = full.shape[1]

    def step(
        carry: tuple[jax.Array, tuple[jax.Array, ...]], i: jax.Array
    ) -> tuple[tuple[jax.Array, tuple[jax.Array, ...]], tuple[jax.Array, ...]]:
        last, (h, prev, older) = carry
        obs = policy._inputs(full[i], angles[i], last)
        cmd, hidden = policy._act(actor, obs, h)
        z = study.inputs(h, prev, older, obs[:, 8:], crop[i])
        return (cmd, run.next_history(hidden, obs, prev, i)), (z, full[i], hidden, cmd)

    init = (jnp.broadcast_to(physics.NEUTRAL, (n, 4)), run.empty(actor, n))
    return jax.lax.scan(step, init, jnp.arange(20))[1]


def dataset(actor: policy.Params, path: Path) -> tuple[jax.Array, ...]:
    """Keep triggered decisions after the first frame from paired native camera streams."""
    with np.load(path) as f:
        gate = f["gate"][:20].copy()
        gate[0] = False
        items = replay(actor, *(jnp.asarray(f[k][:20]) for k in ("full", "crop", "angles")))
    return tuple(jnp.asarray(np.asarray(item)[gate]) for item in items)


def main() -> None:
    """Fit the correction models and record training and held-out errors per seed."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("outputs/roi-native-fit"))
    p.add_argument("--train", type=Path, default=Path("outputs/roi-native-train.npz"))
    p.add_argument("--probe", type=Path, default=Path("outputs/roi-native-probe.npz"))
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(351, 357)))
    p.add_argument("--modes", nargs="+", choices=["v", "h", "vh", "b"], default=["v", "h", "vh"])
    p.add_argument("--steps", type=int, default=16000)
    p.add_argument("--batch", type=int, default=512)
    args = p.parse_args()
    args.out.mkdir(parents=True)
    actor = run.teacher()
    train = dataset(actor, args.train)
    held = dataset(actor, args.probe)
    cfg = dict(**vars(args), train_windows=len(train[0]), probe_windows=len(held[0]))
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2, default=str) + "\n")
    print(cfg)
    fit = study.trainer(args.steps, args.batch)
    results = []
    for seed in args.seeds:
        init = study.initialize(seed, train[0].mean(0), jnp.maximum(0.02, train[0].std(0)))
        for mode in args.modes:
            tag = f"seed{seed}-{mode}"
            params, metrics = fit(
                init, actor, train, jax.random.key(seed + 9300), jnp.array(study.LOSSES[mode])
            )
            np.savez_compressed(args.out / (tag + ".npz"), **jax.device_get(params))
            row = dict(
                model=tag,
                train=np.asarray(metrics).tolist(),
                probe=np.asarray(study.objective(params, actor, *held)).tolist(),
            )
            print(row)
            results.append(row)
            (args.out / "results.json").write_text(
                json.dumps(results, indent=2, allow_nan=False) + "\n"
            )


if __name__ == "__main__":
    main()
