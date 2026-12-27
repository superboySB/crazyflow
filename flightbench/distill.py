"""Imitate a PPO teacher, then aggregate its labels on student flights (DAgger)."""

import argparse
import time
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
import optax
from tensorboard.summary.writer.event_file_writer import EventFileWriter

from . import env, maps, net, plant, student, train


def collect(bank, model, f, key, teacher, learner, beta, args):
    def step(f, key):
        mix, reset = jax.random.split(key)
        expert = j.tanh(net.mean(teacher, env.observe(bank, f, args.teacher_mode)))
        label_cmd = env.command(bank, model, f, expert)
        obs = student.observe(bank, f, args.mode)
        prediction = student.predict(learner, obs)
        student_cmd = student.decode(model, f.body, prediction)
        execute_teacher = jax.random.uniform(mix, (args.envs, 1)) < beta
        cmd = j.where(execute_teacher, label_cmd, student_cmd)
        g, event = env.transition(bank, model, f, expert, explicit=cmd)
        g = train.select(event.done, env.spawn(bank, model, reset, args.envs), g)
        return g, (obs, student.label(model, f.body, label_cmd), event.done, event.success)

    last, (obs, labels, done, wins) = jax.lax.scan(step, f, jax.random.split(key, args.horizon))
    return last, (obs.reshape(-1, obs.shape[-1]), labels.reshape(-1, 5)), done.sum(), wins.sum()


def loss(learner, obs, y):
    diff = student.predict(learner, obs) - y
    return (diff**2 * j.array([1.0, 1.0, 1.0, 0.25, 0.25])).mean()


def build(args, model):
    batch = args.envs * args.horizon
    schedule = optax.cosine_decay_schedule(args.lr, args.iterations * args.updates, alpha=0.08)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(schedule))

    @jax.jit
    def update(bank, f, key, teacher, learner, state, buffer, index, beta):
        k, ks = jax.random.split(key)
        f, chunk, done, wins = collect(bank, model, f, k, teacher, learner, beta, args)
        buffer = jax.tree.map(lambda a, b: a.at[index % args.window].set(b), buffer, chunk)
        used = j.minimum(index + 1, args.window)
        x, y = (v.reshape(-1, v.shape[-1]) for v in buffer)

        def one(carry, key):
            weights, state = carry
            ids = jax.random.randint(key, (args.batch,), 0, batch * used)
            err, gradient = jax.value_and_grad(loss)(weights, x[ids], y[ids])
            updates, state = opt.update(gradient, state)
            return (optax.apply_updates(weights, updates), state), err

        (learner, state), errs = jax.lax.scan(
            one, (learner, state), jax.random.split(ks, args.updates)
        )
        return f, learner, state, buffer, errs.mean(), done, wins

    @jax.jit
    def check(bank, weights):
        return train.validate(bank, model, weights, args.mode, args.validation_size)

    return opt, update, check


def distill(args, bank, tables, functions, seed, teacher, teacher_step):
    out = Path(args.out) / str(seed)
    out.mkdir(parents=True, exist_ok=False)
    opt, update, check = functions
    model = plant.setup(tables)
    keys = jax.random.split(jax.random.key(seed + 1701), 3)
    f = env.spawn(bank, model, keys[0], args.envs)
    width = student.observe(bank, f, args.mode).shape[-1]
    learner = student.init(keys[1], width)
    state = opt.init(learner)
    buffer = tuple(j.zeros((args.window, args.envs * args.horizon, w)) for w in (width, 5))
    train.write(
        out / "config.json",
        dict(
            vars(args),
            seed=seed,
            teacher_step=teacher_step,
            width=width,
            device=jax.devices()[0].device_kind,
            jax=jax.__version__,
            validation_key=train.VAL_KEY,
        ),
    )
    writer = EventFileWriter(str(out / "tensorboard"))
    best = best_bc = -np.inf
    history = []
    start = time.monotonic()
    print("DAgger", args.mode, out, args.envs, teacher_step, flush=True)
    try:
        for i in range(1, args.iterations + 1):
            beta = float(np.clip(1.0 - (i - args.bc) / args.decay, 0.0, 1.0))
            f, learner, state, buffer, err, done, wins = update(
                bank,
                f,
                jax.random.fold_in(keys[2], i),
                teacher,
                learner,
                state,
                buffer,
                j.asarray(i - 1),
                j.asarray(beta),
            )
            if not np.isfinite(float(err)):
                raise ArithmeticError(f"Non-finite student error at {i}")
            train.log(
                writer,
                i,
                {
                    "train/mse": err,
                    "train/teacher_probability": beta,
                    "train/completions": done,
                    "train/wins": wins,
                    "train/labels": i * args.envs * args.horizon,
                },
            )
            if i in (1, 10, args.bc, args.iterations) or i % args.validate_every == 0:
                val = jax.device_get(check(bank, learner))
                metrics = {k: float(x) for k, x in val.items() if k != "case_rates"}
                rates = val["case_rates"].tolist()
                train.log(writer, i, {"validation/" + k: x for k, x in metrics.items()})
                train.log(
                    writer, i, {"cases/" + k: x for k, x in zip(maps.NAMES, rates, strict=True)}
                )
                writer.flush()
                history.append(
                    dict(
                        step=i,
                        elapsed_s=time.monotonic() - start,
                        teacher_probability=beta,
                        **metrics,
                        cases=rates,
                    )
                )
                if i <= args.bc and metrics["quality"] > best_bc:
                    best_bc = metrics["quality"]
                    net.save(out / "bc.npz", learner, args.mode, tables, i)
                if metrics["quality"] > best:
                    best = metrics["quality"]
                    net.save(out / "best.npz", learner, args.mode, tables, i)
                summary = dict(
                    history=history,
                    best=max(history, key=lambda h: h["quality"]),
                    bc=max(
                        (h for h in history if h["step"] <= args.bc), key=lambda h: h["quality"]
                    ),
                )
                train.write(out / "selection.json", summary)
                print(
                    i,
                    "t",
                    round(time.monotonic() - start, 1),
                    "mse",
                    round(float(err), 6),
                    "beta",
                    round(beta, 2),
                    "success",
                    round(metrics["success"], 4),
                    np.round(rates, 3),
                    flush=True,
                )
    finally:
        writer.close()


def main(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--maps", default=maps.DEFAULT)
    p.add_argument("--teachers", default="outputs/route")
    p.add_argument("--out", default="outputs/vision")
    p.add_argument("--mode", choices=["vision", "imu"], default="vision")
    p.add_argument("--seeds", nargs="+", type=int, default=[11, 29, 47])
    p.add_argument("--envs", type=int, default=4096)
    p.add_argument("--horizon", type=int, default=32)
    p.add_argument("--iterations", type=int, default=500)
    p.add_argument("--validate-every", type=int, default=25)
    p.add_argument("--validation-size", type=int, default=512)
    p.add_argument("--bc", type=int, default=100)
    p.add_argument("--decay", type=int, default=140)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--updates", type=int, default=32)
    p.add_argument("--window", type=int, default=8)
    args = p.parse_args(argv)
    if (
        min(
            args.bc,
            args.decay,
            args.window,
            args.envs,
            args.horizon,
            args.batch,
            args.updates,
            args.validate_every,
            args.validation_size,
        )
        < 1
        or args.envs % 8
        or args.validation_size % 8
        or args.iterations < args.bc
    ):
        p.error("Check sample sizes and BC schedule")
    bank = env.load(args.maps)
    functions = None
    for seed in args.seeds:
        teacher, mode, tables, step = net.load(Path(args.teachers) / str(seed) / "best.npz")
        if mode not in ("route", "depth"):
            p.error("Expected a route-conditioned PPO teacher")
        if functions is None:
            args.teacher_mode = mode
            base = tables
            functions = build(args, plant.setup(tables))
        if base != tables or args.teacher_mode != mode:
            p.error("All teachers must use the same calibration and observation layout")
        distill(args, bank, tables, functions, seed, teacher, step)
