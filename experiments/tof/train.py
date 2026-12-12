"""Train matched compact actors with frozen target-encoder JEPA and diagnostic controls."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from data import TEACHERS, config, encode, teacher_params

from crazyflow.tof.policy import Moments, save_policy

WIDTHS = (64, 64, 32)
MODES = ("bc", "jepa", "present", "noaction", "shuffle", "joint", "intact", "sadl")


def sun_objective(weights, batch, mode, coeff, key):
    from sun import auxiliary

    seq = jnp.stack([batch["x"], batch["nxt"], batch["goal"]], axis=1)
    h = encode(weights["encoder"], seq)
    u = jnp.tanh(linear(weights["head"], h[:, 0]))
    imitation = jnp.mean((u - batch["u"][:, :4]) ** 2)
    previous = batch["previous"]
    aux, metrics = auxiliary(weights["sun"], h, batch["u"][:, :4], previous, key, mode)
    return imitation + coeff * aux, (imitation, *metrics)


def windows(path, horizon, stats=None, *, sequence=False, worlds=None, obs_history=False):
    """Shift within each world before flattening. Never cross a reset boundary."""
    with np.load(path) as d:
        x, u, z, done, labels = [d[k] for k in ("x", "u", "z", "done", "labels")]
    if worlds is not None:
        if not 1 <= worlds <= x.shape[1]:
            raise ValueError("invalid number of worlds")
        x, u, z, done, labels = [a[:, :worlds].copy() for a in (x, u, z, done, labels)]
    if not 1 <= horizon < len(x):
        raise ValueError("invalid horizon")
    keep = ~np.logical_or.reduce([done[i : len(x) - horizon + i] for i in range(horizon)])
    if stats is None:
        stats = (z.mean((0, 1)), z.std((0, 1)).clip(min=1.0e-4))
    z = (z - stats[0]) / stats[1]
    actions = np.concatenate([u[i : len(x) - horizon + i] for i in range(horizon)], axis=-1)
    # Labels after the last issued command are the physical state at t+horizon.
    samples = dict(
        x=x[:-horizon][keep], u=actions[keep], z=z[:-horizon][keep], target=z[horizon:][keep]
    )
    if sequence:
        # Use t-1 only inside the same episode. All four channels use the
        # same tanh coordinates as the current action in the forward model.
        previous = np.zeros_like(u)
        previous[1:] = np.where(done[:-1, :, None], 0.0, u[:-1])
        samples["previous"] = samples["x"][:, 272:276] if obs_history else previous[:-horizon][keep]
        samples.update(nxt=x[1 : len(x) - horizon + 1][keep], goal=x[horizon:][keep])
    return samples, labels[horizon - 1 : -1][keep], stats


def init(seed, horizon, extra=False):
    rng = np.random.default_rng(seed)

    def dense(m, n, scale=1.0):
        return {
            "kernel": jnp.array(rng.normal(size=(m, n)), dtype=jnp.float32) * (scale / np.sqrt(m)),
            "bias": jnp.zeros(n),
        }

    dims = (344, *WIDTHS)
    result = dict(
        encoder=tuple(dense(i, j) for i, j in zip(dims, dims[1:])),
        head=dense(WIDTHS[-1], 4, 0.1),
        aux=(dense(WIDTHS[-1] + horizon * 4, 96), dense(96, 64)),
    )
    if extra:
        result["sun"] = dict(
            project=dense(32, 16),
            action=dense(4, 16),
            forward=dense(32, 64),
            next=dense(64, 16),
            inverse=dense(64, 96),
            dist=dense(96, 8, 0.1),
        )
    return result


def linear(layer, x):
    return x @ layer["kernel"] + layer["bias"]


def predict(weights, batch, mode):
    h = encode(weights["encoder"], batch["x"])
    mean = linear(weights["head"], h)
    # The deployed actor has no access to current or future actions. Here they
    # condition only the training-time teacher-forced forward model.
    cmd = jnp.where((mode == 2) | (mode == 3), 0.0, batch["u"])
    inp = jnp.concatenate([h, cmd], axis=-1)
    a, b = weights["aux"]
    return h, jnp.tanh(mean), linear(b, jax.nn.elu(linear(a, inp)))


def objective(weights, batch, mode, coeff):
    _, u, z = predict(weights, batch, mode)
    imitation = jnp.mean((u - batch["u"][:, :4]) ** 2)
    target = jnp.where(mode == 2, batch["z"], batch["target"])
    target = jnp.where(mode == 4, jnp.roll(target, 1, axis=0), target)
    prediction = jnp.mean((z - target) ** 2)
    return imitation + jnp.where(mode == 0, 0.0, coeff) * prediction, (imitation, prediction)


def make_trainer(steps, batch_size, coeff, extra=False):
    schedule = optax.cosine_decay_schedule(0.002, steps, alpha=0.08)
    optimizer = optax.adam(schedule)

    @jax.jit
    def train(weights, data, key, mode):
        def step(carry, i):
            weights, state = carry
            index = jax.random.randint(jax.random.fold_in(key, i), (batch_size,), 0, len(data["x"]))
            batch = jax.tree.map(lambda v: v[index], data)
            if extra:
                aux_key = jax.random.fold_in(jax.random.fold_in(key, i), 17)
                (_, metrics), g = jax.value_and_grad(sun_objective, has_aux=True)(
                    weights, batch, mode, coeff, aux_key
                )
            else:
                (_, metrics), g = jax.value_and_grad(objective, has_aux=True)(
                    weights, batch, mode, coeff
                )
            updates, state = optimizer.update(g, state, weights)
            return (optax.apply_updates(weights, updates), state), metrics

        (weights, _), metrics = jax.lax.scan(
            step, (weights, optimizer.init(weights)), jnp.arange(steps)
        )
        return weights, metrics

    return train


def export(path, w, teacher, meta, count):
    layers = (*w["encoder"], w["head"])
    moments = Moments(teacher["obs_mean"], teacher["obs_var"], jnp.asarray(count))
    save_policy(
        path,
        {
            **meta,
            "env_config": config(5711).to_dict(),
            "hidden_dims": WIDTHS,
            "obs_dim": 344,
            "action_dim": 4,
            "policy_mode": "deterministic_only",
        },
        {"params": {f"layer_{i}": layer for i, layer in enumerate(layers)}},
        moments,
        jnp.zeros(4),
    )


def diagnostics(weights, data, labels, holdout, truth, mode):
    """Independent linear regression on frozen features, fitted on training maps only."""
    h = np.asarray(encode(weights["encoder"], data["x"][:65536]), dtype=np.float64)
    test, action, latent = predict(weights, holdout, mode)
    x = h - h.mean(0)
    cov = x.T @ x / len(x)
    y = labels[: len(x)].astype(np.float64)
    coef = np.linalg.solve(cov + 1.0e-4 * np.eye(h.shape[1]), x.T @ (y - y.mean(0)) / len(x))
    err = truth - ((np.asarray(test) - h.mean(0)) @ coef + y.mean(0))
    r2 = 1 - (err**2).mean(0) / truth.astype(float).var(0)
    capacity = np.linalg.slogdet(np.eye(h.shape[1]) + 9.0 * cov / max(1.0e-6, (h * h).mean()))[1]
    return dict(
        velocity_r2=float(r2[:3].mean()),
        clearance_r2=float(r2[3]),
        distance_r2=float(r2[4]),
        excitation=float(capacity / (h.shape[1] * np.log(10))),
        command_mse=float(jnp.mean((action - holdout["u"][:, :4]) ** 2)),
        future_mse=float(jnp.mean((latent - holdout["target"]) ** 2)) if mode in (1, 3) else None,
        copy_mse=float(jnp.mean((holdout["z"] - holdout["target"]) ** 2)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--teachers", nargs="+", choices=list(TEACHERS), default=list(TEACHERS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[10, 11, 12])
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES[:5]))
    parser.add_argument("--train-worlds", type=int)
    parser.add_argument(
        "--obs-history",
        action="store_true",
        help="Ablation with the normalized observation slice as prior action",
    )
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--coeff", type=float, default=0.05)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch", type=int, default=1024)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "args.json").write_text(json.dumps(vars(args), default=str, indent=2))
    standard = make_trainer(args.steps, args.batch, args.coeff)
    joint = make_trainer(args.steps, args.batch, args.coeff, extra=True)
    sequence = any(MODES.index(v) >= 5 for v in args.modes)
    for name in args.teachers:
        teacher = teacher_params(name)
        data, labels, stats = windows(
            args.data / f"{name}-train.npz",
            args.horizon,
            sequence=sequence,
            worlds=args.train_worlds,
            obs_history=args.obs_history,
        )
        holdout, truth, _ = windows(args.data / f"{name}-probe.npz", args.horizon, stats)
        data, holdout = jax.device_put((data, holdout))
        for seed in args.seeds:
            for variant in args.modes:
                mode = MODES.index(variant)
                initial = init(seed, args.horizon, extra=mode >= 5)
                train = joint if mode >= 5 else standard
                weights, trace = train(initial, data, jax.random.key(seed), jnp.asarray(mode))
                scores = diagnostics(weights, data, labels, holdout, truth, mode)
                meta = dict(
                    history="obs" if args.obs_history else "tanh",
                    teacher=name,
                    seed=seed,
                    variant=variant,
                    horizon=args.horizon,
                    steps=args.steps,
                    coeff=args.coeff,
                    train_samples=len(labels),
                    probe_samples=len(truth),
                )
                out = args.output / f"{name}-{seed}-{variant}"
                metrics = {**meta, **scores, "train_mse_last100": float(trace[0][-100:].mean())}
                if mode >= 5:
                    for k, v in zip(
                        ("prediction", "sigreg", "local_nll", "goal_nll", "bridge"), trace[1:]
                    ):
                        metrics[f"last100_{k}"] = float(v[-100:].mean())
                out.with_suffix(".json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
                export(out.with_suffix(".npz"), weights, teacher, meta, len(labels))
                print(out.name, scores)


if __name__ == "__main__":
    main()
