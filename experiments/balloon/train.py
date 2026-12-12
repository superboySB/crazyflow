"""Paired BPTT trials. Only the auxiliary gradient changes the policy optimization."""

import argparse
import json
import time
import tomllib
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from crazyflow.balloon.config import Config
from crazyflow.balloon.model import sample_batch
from crazyflow.balloon.policy import PolicyParams, apply_policy, init_policy, save_checkpoint
from crazyflow.balloon.rollout import rollout
from crazyflow.balloon.settings import load_settings

Parameters = tuple[PolicyParams, PolicyParams]


def read_config() -> tuple[dict, Config]:
    """Use the four files read by the original dani launcher."""
    training, task = load_settings(Path("config/training.yaml"))
    cfg = Config(
        **task,
        **json.loads(Path("config/camera.json").read_text()),
        model_params=tomllib.loads(Path("config/vehicle.toml").read_text())["cf21B_500"],
        controller_params=tomllib.loads(Path("config/controller.toml").read_text()),
    )
    assert cfg.hardware.enabled
    return training, cfg


def jepa(
    actor: PolicyParams, predictor: PolicyParams, trajectory: dict[str, jax.Array]
) -> tuple[jax.Array, jax.Array]:
    """Forward model conditioned on issued a_t. No gradient via flight or labels."""
    x = jax.lax.stop_gradient(trajectory["observations"])
    a = jax.lax.stop_gradient(trajectory["actions"][:-1])
    z = apply_policy(actor[:-1], x)
    inputs = jnp.concatenate((z[:-1], a), axis=-1)
    pred = apply_policy(predictor, inputs)
    mse = jnp.mean((pred - jax.lax.stop_gradient(z[1:])) ** 2)
    spread = jnp.sqrt(jnp.var(z, axis=(0, 1)) + 1e-4)
    return mse + jnp.mean(jax.nn.relu(0.25 - spread)), mse


def main() -> None:
    """Run paired same-seed fresh starts and export inference-only checkpoints."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--weight", type=float, default=4.0)
    parser.add_argument(
        "--jepa-only",
        action="store_true",
        help="Train only the auxiliary arms when matching same-seed baseline arms already exist.",
    )
    args = parser.parse_args()
    if not np.isfinite(args.weight) or args.weight <= 0 or min(args.batch, args.iterations) < 1:
        parser.error("Weight, batch size and iterations must be positive")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Expected distinct training seeds")
    args.output.mkdir(parents=True, exist_ok=False)
    settings, cfg = read_config()
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(settings["lr"]))

    def init(seed: jax.Array) -> tuple[jax.Array, Parameters, optax.OptState]:
        key, k, ka, kb = jax.random.split(jax.random.key(seed), 4)
        actor = init_policy(k, cfg)
        predictor = [
            {
                "w": jax.random.normal(rng, (d, cfg.hidden)) / jnp.sqrt(float(d)),
                "b": jnp.zeros(cfg.hidden),
            }
            for rng, d in [(ka, cfg.hidden + 4), (kb, cfg.hidden)]
        ]
        params = actor, predictor
        return key, params, opt.init(params)

    def loss(
        params: Parameters, rng: jax.Array, weight: jax.Array
    ) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
        reset, noise = jax.random.split(rng)
        actor, predictor = params
        batch = sample_batch(reset, cfg, args.batch, "noisy")
        result = rollout(actor, batch, cfg, noise)
        aux, mse = jepa(actor, predictor, result)
        return result["loss"] + weight * aux, (result["loss"], mse)

    def step(
        key: jax.Array, params: Parameters, opt_state: optax.OptState, weight: jax.Array
    ) -> tuple[jax.Array, Parameters, optax.OptState, jax.Array]:
        key, rng = jax.random.split(key)
        (value, (task, mse)), grad = jax.value_and_grad(loss, has_aux=True)(params, rng, weight)
        update, opt_state = opt.update(grad, opt_state, params)
        new_params = optax.apply_updates(params, update)
        return key, new_params, opt_state, jnp.stack([value, task, mse, optax.global_norm(grad)])

    arms = [args.weight] if args.jepa_only else [0.0, args.weight]
    seeds = np.repeat(args.seeds, len(arms))
    weights = np.tile(arms, len(args.seeds)).astype("float32")
    keys, params, states = jax.jit(jax.vmap(init))(seeds)
    update_all = jax.jit(jax.vmap(step))
    print(f"{jax.devices()} {args}", flush=True)
    start = time.monotonic()
    with (args.output / "train.jsonl").open("w") as f:
        for i in range(1, args.iterations + 1):
            keys, params, states, stats = update_all(keys, params, states, weights)
            stats = np.asarray(stats)
            if not np.isfinite(stats).all():
                raise FloatingPointError(f"step {i}: {stats}")
            if i == 1 and not args.jepa_only:
                np.testing.assert_array_equal(stats[::2, 1:3], stats[1::2, 1:3])
            if i == 1 or i % 10 == 0 or i == args.iterations:
                record = {
                    "step": i,
                    "seconds": round(time.monotonic() - start, 2),
                    "metrics": ["total", "task", "mse", "grad"],
                    "values": stats.tolist(),
                }
                print(i, record["seconds"], stats[:, 1].round(4), flush=True)
                print(json.dumps(record), file=f, flush=True)
            if i % 100 == 0 or i == args.iterations:
                for j, (s, w) in enumerate(zip(seeds, weights, strict=True)):
                    path = args.output / f"{i}/{s}-{'jepa' if w else 'base'}.npz"
                    actor = jax.tree.map(lambda x: x[j], params[0])
                    save_checkpoint(
                        path,
                        actor,
                        cfg,
                        {
                            "seed": int(s),
                            "iterations": i,
                            "training_scenario": "noisy",
                            "batch_size": args.batch,
                            "jepa_weight": float(w),
                            "lr": settings["lr"],
                        },
                    )


if __name__ == "__main__":
    main()
