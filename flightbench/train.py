"""PPO with batched Crazyflow rollouts and a fixed independent validation set."""

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
import optax
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter

from . import env, maps, net, plant, student

VAL_KEY = 200911
TRANSFER_CASES = (0, 1, 3, 6)


def transfer_bank(bank):
    # Retain exact field indices for forest-low/mid, maze and racing. Exclude the
    # held-out forest-high surface as well as all four held-out routes from JAX.
    ids = j.array(TRANSFER_CASES)
    out = {k: v[ids] for k, v in bank.items() if k not in ("bounds", "field", "sid")}
    visible = j.array([maps.MAP_ID[i] for i in TRANSFER_CASES])
    for k in ("field", "bounds"):
        out[k] = bank[k][visible]
    out["sid"] = j.arange(len(TRANSFER_CASES))
    return out


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def log(writer, i, values):
    writer.add_event(
        Event(
            step=i,
            wall_time=time.time(),
            summary=Summary(
                value=[Summary.Value(tag=k, simple_value=float(v)) for k, v in values.items()]
            ),
        )
    )


def select(cond, a, b):
    return jax.tree.map(
        lambda x, y: j.where(cond.reshape(cond.shape + (1,) * (x.ndim - cond.ndim)), x, y), a, b
    )


def validate(bank, model, weights, mode, n):
    f = env.spawn(bank, model, jax.random.key(VAL_KEY), n, "gust")

    def run(carry, _):
        f, alive = carry
        if mode in ("vision", "imu", "vision_rl", "imu_rl"):
            cmd = student.command(bank, model, f, weights, mode)
            g, e = env.transition(bank, model, f, j.zeros_like(f.previous), explicit=cmd)
        else:
            action = j.tanh(net.mean(weights, env.observe(bank, f, mode)))
            g, e = env.transition(bank, model, f, action)
        return (g, alive & ~e.done), (alive & e.success, alive & e.crash, alive)

    _, (won, crashed, active) = jax.lax.scan(run, (f, j.ones(n, bool)), None, length=env.LIMIT)
    duration = active.sum(0) * plant.DT
    success = won.any(0)
    speed = (bank["length"][f.scene] - 0.4) / duration
    effective = j.mean(success * speed)
    sr = success.mean()
    return dict(
        quality=30.0 * sr + effective,
        success=sr,
        collision=crashed.any(0).mean(),
        progress_speed=effective,
        case_rates=success.reshape(-1, len(bank["sid"])).mean(0),
    )


def gae(reward, done, values, bootstrap):
    def one(carry, inp):
        nv, adv = carry
        r, d, v = inp
        cont = 0.992 * (1.0 - d.astype(j.float32))
        delta = r + cont * nv - v
        adv = delta + cont * 0.95 * adv
        return (v, adv), adv

    return jax.lax.scan(
        one, (bootstrap, j.zeros_like(bootstrap)), (reward, done, values), reverse=True
    )[1]


def actor_input(bank, f, mode):
    if mode.endswith("_rl"):
        return student.augmented(bank, f, bank["prior"], mode)
    return env.observe(bank, f, mode)


def batch_rollout(bank, model, mode, t, params, f, std, key, objective, normalize):
    actor, critic = params

    def collect(f, key):
        obs = actor_input(bank, f, mode)
        mu = net.mean(actor, obs)
        ka, kr = jax.random.split(key)
        action = mu + std * jax.random.normal(ka, mu.shape)
        applied = j.tanh(action)
        explicit = student.residual(model, f.body, obs, applied) if mode.endswith("_rl") else None
        g, event = env.transition(bank, model, f, applied, explicit=explicit)
        domain = "train" if objective == "standard" else "storm"
        initial = env.spawn(bank, model, kr, len(f.scene), domain)
        if objective == "robust":
            # A stronger gate and safety cost, plus a perception-aware yaw term.
            ref = env.guide(bank, f.scene, f.progress)
            q = f.body.quat
            yaw = 2 * j.arctan2(q[:, 2], q[:, 3])
            heading = j.arctan2(ref[:, 4], ref[:, 3])
            deviation = env.norm(f.body.pos - ref[:, :3])
            extra = (
                6.0 * event.success
                + 2.0 * event.reached
                - 8.0 * event.crash
                - 8.0 * event.timeout
                - 3.0 * j.maximum(0.5 - event.gap, 0.0)
                - 0.6 * deviation**2
                - 0.1 * (1 - j.cos(yaw - heading))
            )
            event = event._replace(reward=event.reward + extra)
        g = select(event.done, initial, g)
        return g, (obs, action, mu, event.reward, event.done, event.success, event.crash)

    last, tr = jax.lax.scan(collect, f, jax.random.split(key, t))
    obs, action, mu, reward, done, success, crash = tr
    values = net.value(critic, obs)
    boot = net.value(critic, actor_input(bank, last, mode))
    adv = gae(0.20 * reward, done, values, boot)
    data = (
        obs,
        action,
        mu,
        (adv - adv.mean()) / (adv.std() + 1e-6) if normalize else adv,
        adv + values,
    )
    flat = jax.tree.map(lambda a: a.reshape((-1, *a.shape[2:])), data)
    stats = dict(
        reward=reward.mean(),
        completions=done.sum(),
        wins=success.sum(),
        crashes=crash.sum(),
        target_mps=(3.5 + 3 * j.tanh(mu[..., 0])).mean(),
    )
    if mode.endswith("_rl"):
        stats.pop("target_mps")
        stats["residual_ax"] = (2.4 * j.tanh(mu[..., 0])).mean()
    return last, flat, stats


def loss(params, data, std):
    actor, critic = params
    obs, a, old, adv, target = data
    mean = net.mean(actor, obs)
    diff = 0.5 * (((a - old) / std) ** 2 - ((a - mean) / std) ** 2).sum(-1)
    ratio = j.exp(j.clip(diff, -20.0, 20.0))
    policy = -j.minimum(ratio * adv, j.clip(ratio, 0.8, 1.2) * adv).mean()
    vloss = 0.5 * ((net.value(critic, obs) - target) ** 2).mean()
    return policy + 0.5 * vloss, j.array(
        [policy, vloss, ((ratio - 1) - diff).mean(), (j.abs(ratio - 1) > 0.2).mean()]
    )


def build(args, tables):
    model = plant.setup(tables)
    total = args.envs * args.horizon * args.chunks
    per_step = args.epochs * args.minibatches
    schedule = optax.cosine_decay_schedule(args.lr, per_step * args.iterations, alpha=0.08)
    opt = optax.chain(optax.clip_by_global_norm(3.0), optax.adam(schedule, eps=1e-5))

    @jax.jit
    def update(bank, f, params, state, key, fraction):
        kr, ko = jax.random.split(key)
        std = j.array([0.24, 0.18, 0.18, 0.14]) * (1.0 - 0.62 * fraction)

        def rollout(f, key):
            last, data, stats = batch_rollout(
                bank,
                model,
                args.mode,
                args.horizon,
                params,
                f,
                std,
                key,
                args.objective,
                args.chunks == 1,
            )
            return last, (data, stats)

        if args.chunks == 1:
            last, (batch, stats) = rollout(f, kr)
        else:
            # Same policy, same GAE horizon, same minibatches and total samples.
            last, (blocks, counts) = jax.lax.scan(rollout, f, jax.random.split(kr, args.chunks))
            obs, action, mu, adv, target = jax.tree.map(
                lambda a: a.reshape((-1, *a.shape[2:])), blocks
            )
            batch = (obs, action, mu, (adv - adv.mean()) / (adv.std() + 1e-6), target)
            stats = {
                k: v.mean() if k in ("reward", "target_mps", "residual_ax") else v.sum()
                for k, v in counts.items()
            }

        def epoch(carry, key):
            indices = jax.random.permutation(key, total).reshape(args.minibatches, -1)

            def one(carry, ids):
                params, state = carry
                mb = jax.tree.map(lambda x: x[ids], batch)
                (_, metrics), grad = jax.value_and_grad(loss, has_aux=True)(params, mb, std)
                changes, state = opt.update(grad, state)
                return (optax.apply_updates(params, changes), state), metrics

            return jax.lax.scan(one, carry, indices)

        (params, state), metrics = jax.lax.scan(
            epoch, (params, state), jax.random.split(ko, args.epochs)
        )
        stats.update(
            dict(zip(("policy", "critic", "kl", "clipped"), metrics.mean((0, 1)), strict=True))
        )
        return last, params, state, stats

    @jax.jit
    def check(bank, actor):
        return validate(bank, model, bank.get("prior", ()) + actor, args.mode, args.validation_size)

    return opt, schedule, update, check


def train(args, bank, tables, functions, seed, out):
    out.mkdir(parents=True, exist_ok=False)
    opt, schedule, update, check = functions
    model = plant.setup(tables)
    keys = jax.random.split(jax.random.key(seed), 4)
    f = env.spawn(
        bank, model, keys[0], args.envs, "train" if args.objective == "standard" else "storm"
    )
    width = actor_input(bank, f, args.mode).shape[-1]
    actor = net.init(keys[1], width, 4)
    if args.mode.endswith("_rl"):
        # Residual actions start near zero. The standard route actor starts slower.
        actor = actor[:-1] + ((actor[-1][0], -net.SHIFT),)
    params = (actor, net.init(keys[2], width, 1))
    state = opt.init(params)
    config = {
        **vars(args),
        "seed": seed,
        "out": str(out),
        "jax": jax.__version__,
        "device": jax.devices()[0].device_kind,
        "width": width,
        "validation_key": VAL_KEY,
        "tables": tables,
        "samples_per_step": args.envs * args.horizon * args.chunks,
    }
    write(out / "config.json", config)
    writer = EventFileWriter(str(out / "tensorboard"))
    print("PPO", out, args.envs, args.horizon, args.iterations, config["device"], flush=True)
    best = -np.inf
    elapsed = valid = 0.0
    history = []
    start = time.monotonic()
    totals = {}
    try:
        for step in range(args.iterations + 1):
            if step:
                t = time.monotonic()
                f, params, state, values = update(
                    bank,
                    f,
                    params,
                    state,
                    jax.random.fold_in(keys[3], step),
                    j.asarray(step / args.iterations),
                )
                stats = {k: float(v) for k, v in jax.device_get(values).items()}
                elapsed += time.monotonic() - t
                if not all(np.isfinite(list(stats.values()))):
                    raise ArithmeticError(f"Non-finite PPO statistics at {step}")
                for k in ("wins", "completions", "crashes"):
                    totals[k] = totals.get(k, 0) + stats[k]
                samples = args.envs * args.horizon * args.chunks * step
                stats.update(
                    lr=schedule(step * args.epochs * args.minibatches),
                    samples=samples,
                    samples_per_second=samples / elapsed,
                )
                log(writer, step, {"train/" + k: v for k, v in stats.items()})
                if step in (1, 2, 5, 10) or step % 50 == 0:
                    print(
                        step,
                        "train",
                        round(elapsed, 2),
                        "s",
                        "reward",
                        round(stats["reward"], 3),
                        "target" if "target_mps" in stats else "delta_ax",
                        round(stats.get("target_mps", stats.get("residual_ax")), 3),
                        "KL",
                        round(stats["kl"], 4),
                        "samples/s",
                        round(samples / elapsed),
                        flush=True,
                    )
            if step in (0, 10, args.iterations) or step % args.validate_every == 0:
                t = time.monotonic()
                val = jax.device_get(check(bank, params[0]))
                valid += time.monotonic() - t
                metrics = {k: float(x) for k, x in val.items() if k != "case_rates"}
                rates = val["case_rates"].tolist()
                log(writer, step, {"validation/" + k: x for k, x in metrics.items()})
                log(writer, step, {"cases/" + k: x for k, x in zip(args.cases, rates, strict=True)})
                writer.flush()
                history.append(
                    dict(step=step, train_s=elapsed, validation_s=valid, **metrics, cases=rates)
                )
                if metrics["quality"] > best:
                    best = metrics["quality"]
                    net.save(
                        out / "best.npz", bank.get("prior", ()) + params[0], args.mode, tables, step
                    )
                summary = dict(
                    history=history,
                    best=max(history, key=lambda h: h["quality"]),
                    elapsed_s=time.monotonic() - start,
                    **totals,
                )
                write(out / "selection.json", summary)
                print(
                    step,
                    "validation",
                    round(metrics["quality"], 3),
                    round(metrics["success"], 4),
                    round(metrics["progress_speed"], 3),
                    np.round(rates, 3),
                    "elapsed",
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
    finally:
        writer.close()


def main(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--maps", default=maps.DEFAULT)
    p.add_argument("--model-params", default="config/vehicle.toml")
    p.add_argument("--controller-params", default="config/controller.toml")
    p.add_argument("--out", default="outputs/ppo")
    p.add_argument("--mode", choices=["route", "depth", "vision_rl", "imu_rl"], default="route")
    p.add_argument("--priors", help="Directory of DAgger students, required for *_rl")
    p.add_argument(
        "--transfer", action="store_true", help="Train and validate on cases 0,1,3,6 only"
    )
    p.add_argument("--seeds", nargs="+", type=int, default=[11, 29, 47])
    p.add_argument("--envs", type=int, default=8192)
    p.add_argument("--horizon", type=int, default=32)
    p.add_argument("--chunks", type=int, default=1)
    p.add_argument("--objective", choices=["standard", "robust"], default="standard")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatches", type=int, default=8)
    p.add_argument("--lr", type=float, default=0.00045)
    p.add_argument("--iterations", type=int, default=1200)
    p.add_argument("--validate-every", type=int, default=50)
    p.add_argument("--validation-size", type=int, default=512)
    args = p.parse_args(argv)
    if (
        args.envs % 8
        or args.validation_size % 8
        or args.envs * args.horizon % args.minibatches
        or min(
            args.iterations,
            args.envs,
            args.chunks,
            args.horizon,
            args.minibatches,
            args.epochs,
            args.validation_size,
            args.validate_every,
        )
        < 1
    ):
        p.error("Check batch divisibility, positive counts and multiples of 8 for each scene")
    bank = env.load(args.maps)
    args.cases = maps.NAMES
    if args.transfer:
        bank = transfer_bank(bank)
        args.cases = [maps.NAMES[i] for i in TRANSFER_CASES]
    tables = plant.tables(args.model_params, args.controller_params)
    functions = build(args, tables)
    for seed in args.seeds:
        if args.mode.endswith("_rl"):
            if not args.priors or args.transfer:
                p.error("Residual PPO requires --priors and uses all eight courses")
            prior, mode, calibration, step = net.load(Path(args.priors) / str(seed) / "best.npz")
            if mode + "_rl" != args.mode or len(prior) != 4 or calibration != tables:
                p.error("The DAgger observation layout or vehicle calibration does not match")
            args.prior_step = step
            bank["prior"] = prior
        train(args, bank, tables, functions, seed, Path(args.out) / str(seed))
