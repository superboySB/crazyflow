"""Matched mini-batches, initial parameters, optimizer and deployment network across arms."""

import argparse
import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from policy import Params, action, deploy, initialize, load, loss, save

State = tuple[Params, optax.OptState, jax.Array]
Transitions = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]

ARMS = {
    "bc": (1.0, 0.0, 0.0, 0.0),
    "local": (1.0, 0.5, 0.1, 0.0),
    "hybrid": (1.0, 0.5, 0.1, 0.005),
    "strong": (1.0, 0.5, 0.1, 0.05),
    "inv": (1.0, 0.5, 0.0, 0.0),
    "fwd": (1.0, 0.0, 0.1, 0.0),
    "tan": (1.0, 0.0, 0.0, 0.005),
    "noinv": (1.0, 0.0, 0.1, 0.005),
    "nofwd": (1.0, 0.5, 0.0, 0.005),
}


def transitions(name: str, split: str) -> Transitions:
    """Remove transitions across resets and beyond initial balloon contact."""
    path = Path(f"/data/{name}-{split}.npz")
    with np.load(path) as f:
        i, j = np.where(~f["done"][:-1])
        x = f["x"]
        return (x[i, j], f["u"][i, j], x[i + 1, j], f["labels"][i, j])


def make_optimizer(
    steps: int, freeze_encoder: bool = False
) -> tuple[optax.GradientTransformation, Callable]:
    """Construct a fresh optimizer and its 200-step compiled update."""
    schedule = optax.cosine_decay_schedule(1e-3, steps, alpha=0.1)
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(schedule))

    @jax.jit
    def block(
        state: State, samples: tuple[jax.Array, ...], weights: jax.Array
    ) -> tuple[State, jax.Array]:
        def step(carry: State, _: None) -> tuple[State, jax.Array]:
            p, opt, key = carry
            key, batch_key = jax.random.split(key)
            idx = jax.random.randint(batch_key, (512,), 0, samples[0].shape[0])
            batch = tuple(x[idx] for x in samples)
            (_, terms), g = jax.value_and_grad(loss, has_aux=True)(p, *batch, weights)
            if freeze_encoder:
                g["enc"] = jax.tree.map(jnp.zeros_like, g["enc"])
            updates, opt = tx.update(g, opt, p)
            return (optax.apply_updates(p, updates), opt, key), terms

        next_state, terms = jax.lax.scan(step, state, None, length=200)
        return next_state, terms.mean(0)

    return tx, block


@jax.jit
def features(p: Params, x: np.ndarray) -> tuple[jax.Array, jax.Array]:
    """Evaluate both action predictions and encoder features for held-out probes."""
    raw, z, _, _ = deploy(p, x)
    return jnp.tanh(raw), z


def probe(p: Params, fit: Transitions, test: Transitions) -> dict[str, float | list[float]]:
    """Velocity, obstacle clearance and distance, or relative position and velocity, at t+1."""
    x, _, _, y = fit
    xt, ut, _, yt = test
    h = np.asarray(features(p, x)[1], float)
    out, ht = [np.asarray(q, float) for q in features(p, xt)]
    mu, std = h.mean(0), h.std(0).clip(1e-6)
    h, ht = (h - mu) / std, (ht - mu) / std
    y = y.astype(float)
    w = np.linalg.solve(h.T @ h + np.eye(h.shape[1]), h.T @ (y - y.mean(0)))
    estimate = ht @ w + y.mean(0)
    r2 = 1 - ((estimate - yt) ** 2).mean(0) / yt.astype(float).var(0)
    return {"mse": float(((ut - out) ** 2).mean()), "r2": r2.tolist()}


def run(args: argparse.Namespace) -> None:
    """Train paired students and export the final step and its probe measurements."""
    out = Path("/results") / args.stage / args.task
    out.mkdir(exist_ok=True, parents=True)
    train = transitions(args.task, "train")
    test = transitions(args.task, "probe")
    select = np.random.default_rng(414).choice(len(train[0]), 32768, replace=False)
    fit = tuple(a[select] for a in train)
    samples = jax.device_put(train[:3])
    source_stage = {"readout": "confirm", "refit": "replica"}.get(args.stage)
    readout = source_stage is not None
    tx, block = make_optimizer(args.steps, freeze_encoder=readout)
    print(args.task, len(train[0]), len(fit[0]), len(test[0]), jax.devices())
    for seed in args.seeds:
        fit_seed = seed + 10000 if readout else seed
        p0 = initialize(fit_seed, train[0].shape[1])
        for arm in args.arms:
            stem = out / f"{seed}-{arm}"
            if stem.with_suffix(".npz").exists():
                raise FileExistsError(stem)
            start = p0
            if readout:
                source = Path("/results") / source_stage / args.task / f"{seed}-{arm}.npz"
                start = {**p0, "enc": load(source)["enc"]}
            state = start, tx.init(start), jax.random.key(fit_seed)
            initial_weights = ARMS["bc"] if readout else ARMS[arm]
            weights = jnp.array(initial_weights)
            curve = []
            for step in range(200, args.steps + 1, 200):
                if args.stage == "warm" and step > 1200:
                    weights = jnp.array(ARMS["bc"])
                state, terms = block(state, samples, weights)
                curve.append([step] + np.asarray(terms).tolist())
            if not np.isfinite(curve).all():
                raise ValueError(f"Nonfinite training loss: {stem}")
            checkpoint = stem.with_suffix(".npz")
            save(checkpoint, state[0], test[0][:8])
            policy = load(checkpoint)
            with np.load(checkpoint) as f:
                np.testing.assert_allclose(action(policy, f["x"]), f["u"], atol=1e-6)
            metrics = probe(policy, fit, test)
            info = dict(
                task=args.task,
                seed=seed,
                arm=arm,
                steps=args.steps,
                train=len(train[0]),
                fit=len(select),
                probe=len(test[0]),
                weights=initial_weights,
                curve=curve,
                **metrics,
                sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            )
            if readout:
                for a, b in zip(
                    jax.tree.leaves(policy["enc"]), jax.tree.leaves(start["enc"]), strict=True
                ):
                    np.testing.assert_array_equal(a, b)
                info["readout_seed"] = fit_seed
                info["encoder_source_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
            if args.stage == "warm":
                info["switch_to_bc_after"] = 1200
            stem.with_suffix(".json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
            print(stem, "last", curve[-1], metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["ppo", "appo", "balloon"])
    parser.add_argument(
        "stage", choices=["short", "long", "confirm", "warm", "readout", "replica", "refit"]
    )
    parser.add_argument("--steps", required=True, type=int)
    parser.add_argument("--seeds", required=True, nargs="+", type=int)
    parser.add_argument(
        "--arms", nargs="+", choices=ARMS, default=["bc", "local", "hybrid", "strong"]
    )
    args = parser.parse_args()
    if args.steps <= 0 or args.steps % 200:
        parser.error("--steps must be a positive multiple of 200")
    run(args)
