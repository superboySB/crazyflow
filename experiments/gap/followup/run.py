"""Recover missing frames by matching a frozen actor's latent transition and action."""

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments.gap.dropout import missing_frames
from experiments.gap.run import SOURCE, encode, probe_data, record, scene
from zuanfeng import bundle, physics, policy, task, vision


def teacher():
    return jax.tree.map(jnp.asarray, bundle.extract(SOURCE, 3))


def initial(seed):
    k = jax.random.split(jax.random.key(seed), 3)
    widths = [120, 128, 128, 8]
    model = {}
    for i, key in enumerate(k):
        n, m = widths[i : i + 2]
        model[f"w{i}"] = jax.random.normal(key, (n, m)) * ((1.2 if i < 2 else 0.05) / n**0.5)
        model[f"b{i}"] = jnp.zeros(m)
    return model


def features(h, prev, older, side):
    # Prior GRU state, two real image measurements, current IMU, previous actual command.
    return jnp.concatenate(
        [
            h,
            prev[..., :8],
            prev[..., :8] - older[..., :8],
            side[..., :2],
            side[..., :2] - prev[..., 8:10],
            side[..., 2:],
        ],
        -1,
    )


def estimate(p, norm, h, prev, older, side):
    x = (features(h, prev, older, side) - norm[0]) / norm[1]
    for i in range(3):
        x = x @ p[f"w{i}"] + p[f"b{i}"]
        if i < 2:
            x = jax.nn.silu(x)
    return prev[..., :8] + x


def observe(actor, p, norm, h, prev, older, obs, missing):
    predicted = estimate(p, norm, h, prev, older, obs[:, 8:])
    obs = obs.at[:, :8].set(jnp.where(missing[:, None], predicted, obs[:, :8]))
    action, h = policy._act(actor, obs, h)
    return action, h, obs


@jax.jit
def training_set(actor, key):
    s = scene(key, 128, True)
    _, obs, u = record(actor, s)
    h = encode(actor, obs)
    older = jnp.concatenate([obs[:1], obs[:-2]], 0)
    return h[:-1], obs[:-1], older, obs[1:, :, 8:], u[1:], h[1:]


def prepare(actor, seed, batches):
    trajectories = [
        training_set(actor, jax.random.fold_in(jax.random.key(seed), i)) for i in range(batches)
    ]
    data = jax.tree.map(
        lambda *xs: jnp.concatenate(xs, 1).reshape(-1, xs[0].shape[-1]), *trajectories
    )
    x = features(*data[:4])
    return data, (x.mean(0), jnp.maximum(x.std(0), 0.02))


def trainer(steps, batch):
    opt = optax.adam(optax.cosine_decay_schedule(0.002, steps, alpha=0.05))

    def loss(p, actor, norm, sample, weight):
        h, prev, older, side, u, target = sample
        predicted = estimate(p, norm, h, prev, older, side)
        out, latent = policy._act(actor, jnp.concatenate([predicted, side], -1), h)
        imitation = jnp.mean(((out - u) / policy.ACRO_SCALE) ** 2)
        pred = jnp.mean((latent - target) ** 2)
        return imitation + weight * pred, jnp.array([imitation, pred])

    @jax.jit
    def fit(p, actor, norm, data, key, weight):
        def step(carry, i):
            p, state = carry
            index = jax.random.randint(jax.random.fold_in(key, i), (batch,), 0, len(data[0]))
            subset = jax.tree.map(lambda x: x[index], data)
            (_, value), grad = jax.value_and_grad(loss, has_aux=True)(
                p, actor, norm, subset, weight
            )
            updates, state = opt.update(grad, state, p)
            return (optax.apply_updates(p, updates), state), value

        (p, _), trace = jax.lax.scan(step, (p, opt.init(p)), jnp.arange(steps))
        return p, trace[-100:].mean(0)

    return fit


def empty(actor, n):
    return policy.empty_history(actor, n), jnp.zeros((n, 14)), jnp.zeros((n, 14))


def next_history(h, obs, prev, i):
    return h, obs, jnp.where(i == 0, obs, prev)


@jax.jit
def evaluate(actor, p, norm, key):
    s = scene(key, 128, False)
    missing = missing_frames(jax.random.split(key, 3)[1], 128)

    def step(carry, i):
        x, last, hist = carry
        image = vision.render(x[:, :3], physics.rotation(x), s.roll, s.half, s.sensor_keys[i])
        obs = policy._inputs(vision.features(image), physics.angles(x), last)
        action, h, obs = observe(actor, p, norm, *hist, obs, missing[i])
        y, ticks = physics.step(x, last, action, s.disturbances[i])
        return (y, action, next_history(h, obs, hist[1], i)), ticks

    init = (s.initial, jnp.broadcast_to(physics.NEUTRAL, (128, 4)), empty(actor, 128))
    _, ticks = jax.lax.scan(step, init, jnp.arange(task.N))
    result = task.assess(ticks, s)
    return result["success"], result["margin"], missing.sum(0), result["valid"]


@jax.jit
def probe_batch(actor, p, norm, key):
    obs, actions, narrow = probe_data(actor, key)
    missing = missing_frames(jax.random.split(key, 3)[1], 128)

    def step(hist, i):
        u, h, o = observe(actor, p, norm, *hist, obs[i], missing[i])
        return next_history(h, o, hist[1], i), (u, h)

    _, (u, h) = jax.lax.scan(step, empty(actor, 128), jnp.arange(task.N))
    out = jnp.mean(((u - actions) / policy.ACRO_SCALE) ** 2, -1)
    err = jnp.mean((h - encode(actor, obs)) ** 2, -1)
    return h, narrow, missing, out, err


def probe(actor, p, norm, seed):
    batches = [probe_batch(actor, p, norm, jax.random.key(seed + j)) for j in range(8)]
    h, narrow, mask, uerr, herr = [np.concatenate(v, axis=1)[8:16] for v in zip(*batches)]

    def subset(split):
        x = h[:, split][mask[:, split]].astype(float)
        y = narrow[:, split][mask[:, split]].astype(float)
        return x, y

    x, y = subset(slice(512))
    z, truth = subset(slice(512, None))
    x0 = x - x.mean(0)
    w = np.linalg.solve(x0.T @ x0 + 0.01 * np.eye(96), x0.T @ (y - y.mean()))
    error = truth - (z - x.mean(0)) @ w - y.mean()
    mse = (error**2).mean()
    return dict(
        probe_train=len(y),
        probe_test=len(truth),
        rmse_mm=float(np.sqrt(mse)),
        r2=float(1 - mse / truth.var()),
        action_mse=float(uerr[:, 512:][mask[:, 512:]].mean()),
        hidden_mse=float(herr[:, 512:][mask[:, 512:]].mean()),
    )


def assess(actor, p, norm, args):
    batches = [
        evaluate(actor, p, norm, jax.random.key(args.eval_seed + i))
        for i in range(args.eval_batches)
    ]
    flags, margins, drops, valid = [np.concatenate(v) for v in zip(*batches)]
    return (
        flags,
        margins,
        dict(
            n=len(flags),
            success=int(flags.sum()),
            drops=int(drops.sum()),
            valid=int(valid.sum()),
            overlap=int(np.isfinite(margins).sum()),
            median_mm=float(np.median(margins) * 1000),
            **probe(actor, p, norm, args.probe_seed),
        ),
    )


def save(path, p, norm):
    np.savez_compressed(
        path, **jax.device_get(p), mean=np.asarray(norm[0]), scale=np.asarray(norm[1])
    )


def load(path):
    with np.load(path) as file:
        return (
            {k: jnp.asarray(file[k]) for k in file if k not in ("mean", "scale")},
            (jnp.asarray(file["mean"]), jnp.asarray(file["scale"])),
        )


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    choice = ap.add_mutually_exclusive_group(required=True)
    choice.add_argument("--output", type=Path)
    choice.add_argument("--checkpoint", type=Path)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--train-batches", type=int, default=32)
    ap.add_argument("--eval-batches", type=int, default=32)
    ap.add_argument("--eval-seed", type=int, default=481144)
    ap.add_argument("--probe-seed", type=int, default=743318)
    ap.add_argument("--seeds", type=int, nargs="+", default=[911, 912, 913, 914, 915])
    ap.add_argument("--weights", type=float, nargs="+", default=[0.0, 1.0, 10.0])
    return ap


def start(args, actor):
    if args.checkpoint:
        print(json.dumps(assess(actor, *load(args.checkpoint), args)[-1]))
        return False
    assert args.weights[0] == 0.0
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "config.json").write_text(json.dumps(vars(args), indent=2, default=str) + "\n")
    return True


def report(args, rows, records, seed, weight, p, norm, actor, metrics, t0):
    tag = f"seed{seed}-weight{weight:g}"
    save(args.output / f"{tag}.npz", p, norm)
    flags, margins, row = assess(actor, p, norm, args)
    records[tag] = flags
    records[tag + "-mm"] = margins * 1000
    ref = records[f"seed{seed}-weight0"]
    row.update(
        seed=seed,
        weight=weight,
        wins=int((flags & ~ref).sum()),
        losses=int((~flags & ref).sum()),
        final_metrics=metrics,
    )
    print(round(time.monotonic() - t0, 2), json.dumps(row))
    rows.append(row)
    (args.output / "results.json").write_text(json.dumps(rows, allow_nan=False, indent=2) + "\n")
    np.savez_compressed(args.output / "episodes.npz", **records)


def main():
    args = parser().parse_args()
    actor = teacher()
    if not start(args, actor):
        return
    t0 = time.monotonic()
    fit = trainer(args.steps, args.batch)
    rows, records = [], {}
    for seed in args.seeds:
        data, norm = prepare(actor, seed, args.train_batches)
        for weight in args.weights:
            p, trace = fit(
                initial(seed), actor, norm, data, jax.random.key(seed + 20000), jnp.float32(weight)
            )
            report(
                args, rows, records, seed, weight, p, norm, actor, np.asarray(trace).tolist(), t0
            )


if __name__ == "__main__":
    main()
