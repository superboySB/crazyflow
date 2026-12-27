"""Roll out continuous 10 s episodes. Optimise in windows of 50 control steps."""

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

from . import loop, measure, net, plant, task

T = 50


def gae(rewards, v, last, done):
    cont = 0.995 * (1.0 - done)
    delta = rewards - v + cont * j.concatenate((v[1:], last[None]))

    def backward(a, data):
        residual, c = data
        a = residual + a * c * 0.965
        return a, a

    adv = jax.lax.scan(backward, j.zeros_like(last), (delta, cont), reverse=True)[1]
    return (adv - adv.mean()) / (adv.std() + 1e-6), adv + v


def optimize(opt, params, mom, g):
    updates, mom = opt.update(g, mom, params)
    return optax.apply_updates(params, updates), mom


def trainer(a, model):
    method = a.method
    pathwise = method in task.GRAD
    batches = 8
    epochs = 3
    size = 1 if pathwise else batches * epochs
    lr = a.lr if a.lr is not None else (0.002 if pathwise else 0.00038)
    opt = optax.chain(
        optax.clip_by_global_norm(0.7),
        optax.adam(optax.cosine_decay_schedule(lr, size * a.steps, alpha=0.06), eps=1e-5),
    )

    def objective(actor, state, s, start):
        def one(x, _):
            obs, base = loop.inputs(x, s, method)
            action = loop.command(model, method, base, net.predict(actor, obs))
            y, r, d, fail = loop.transition(model, x, s, action, method)
            loss = -r / task.SCALE + d
            return loop.reset_if(fail, start, y), (loss.mean(), r.mean(), d.mean(), fail.mean())

        y, (loss, r, d, f) = jax.lax.scan(jax.checkpoint(one), state, None, length=T)
        return loss.mean(), (y, dict(reward=r.mean(), error=d.mean(), resets=f.mean()))

    def grad_step(params, mom, state, s, start, key, progress):
        (_, (x, stats)), g = jax.value_and_grad(objective, has_aux=True)(params, state, s, start)
        stats["grad"] = optax.global_norm(g)
        return (*optimize(opt, params, mom, g), x, stats)

    def ppo_step(params, mom, state, s, start, key, progress):
        actor, critic = params
        sample, shuffle = jax.random.split(key)
        sigma = (0.02 + 0.16 * (1.0 - progress)) * (0.67 if method == "direct" else 1.0)

        def act(x, noise):
            obs, base = loop.inputs(x, s, method)
            mean = net.predict(actor, obs)
            v = net.predict(critic, obs)[:, 0]
            raw = mean + noise * sigma
            action = loop.command(model, method, base, raw)
            y, r, d, fail = loop.transition(model, x, s, action, method)
            return loop.reset_if(fail, start, y), (obs, raw, v, (noise**2).sum(-1), r, d, fail)

        x, (obs, raw, v, z, r, d, fail) = jax.lax.scan(
            act, state, jax.random.normal(sample, (T, a.envs, 4))
        )
        last = net.predict(critic, loop.inputs(x, s, method)[0])[:, 0]
        shaped = (
            (r - (0 if method == "direct" else task.CENTER)) / task.SCALE - 5.0 * fail - a.aim * d
        )
        adv, returns = gae(shaped, v, last, fail)
        total = a.envs * T
        data = jax.tree.map(lambda t: t.reshape((total, *t.shape[2:])), (obs, raw, z, adv, returns))

        def criterion(params, batch):
            o, u, z, adv, ret = batch
            mean = net.predict(params[0], o)
            value = net.predict(params[1], o)[:, 0]
            change = 0.5 * (z - (((u - mean) / sigma) ** 2).sum(-1))
            ratio = j.exp(j.clip(change, -12.0, 12.0))
            pg = -j.minimum(ratio * adv, j.clip(ratio, 0.8, 1.2) * adv).mean()
            vf = ((value - ret) ** 2).mean()
            return pg + 0.25 * vf, ((ratio - 1.0 - change).mean(), vf)

        def learn(carry, idx):
            subset = jax.tree.map(lambda t: t[idx], data)
            (_, stats), g = jax.value_and_grad(criterion, has_aux=True)(carry[0], subset)
            return optimize(opt, *carry, g), stats

        idx = jax.vmap(lambda k: jax.random.permutation(k, total))(
            jax.random.split(shuffle, epochs)
        )
        (params, mom), (kl, vf) = jax.lax.scan(
            learn, (params, mom), idx.reshape(-1, total // batches)
        )
        return (
            params,
            mom,
            x,
            dict(
                reward=r.mean(),
                error=d.mean(),
                resets=fail.mean(),
                kl=kl.mean(),
                value_loss=vf.mean(),
                sigma=sigma,
            ),
        )

    return jax.jit(grad_step if pathwise else ppo_step), opt


def report(writer, path, t, info, section):
    info = {k: float(u) for k, u in info.items()}
    if not np.isfinite(list(info.values())).all():
        raise FloatingPointError(info)
    with path.open("a") as f:
        print(json.dumps(dict(step=t, section=section, **info)), file=f)
    event = Summary(
        value=[Summary.Value(tag=f"{section}/{k}", simple_value=v) for k, v in info.items()]
    )
    writer.add_event(Event(wall_time=time.time(), step=t, summary=event))
    writer.flush()
    print(t, section, " ".join(f"{k}={v:.6g}" for k, v in info.items()), flush=True)


def run(a):
    if a.envs % 4 or min(a.envs, a.check, a.steps) <= 0:
        raise ValueError("Use a positive multiple of 4 environments, positive steps/check")
    if a.lag_ms is not None and (a.lag_ms < 0 or a.lag_ms % (task.TICKS * 2)):
        raise ValueError("Use a whole number of control periods for --lag-ms")
    start_time = time.monotonic()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(
        **vars(a),
        device=jax.devices()[0].device_kind,
        jax=jax.__version__,
        task=task.TITLE,
        samples=a.steps * a.envs * T,
        window=T,
    )
    print(meta, flush=True)
    with (out / "config.json").open("x") as f:
        json.dump(meta, f, indent=2)
    model = plant.setup(a.model_params, a.controller_params)
    valid = jax.jit(lambda key: loop.scene(key, 256, "train", a.level))(jax.random.key(92571))
    width = loop.inputs(loop.start(model, valid), valid, a.method)[0].shape[-1]
    keys = jax.random.split(jax.random.key(a.seed), 4)
    actor = net.load(a.init)[1] if a.init else net.init(keys[0], width, 4)
    pathwise = a.method in task.GRAD
    params = actor if pathwise else (actor, net.init(keys[1], width, 1))
    update, opt = trainer(a, model)
    mom = opt.init(params)

    def new(key):
        s = loop.scene(key, a.envs, "train", a.level)
        if a.lag_ms is not None:
            ticks = a.lag_ms // (task.TICKS * 2)
            lag = jax.random.randint(jax.random.fold_in(key, 77), (a.envs,), 0, ticks + 1)
            return s._replace(delay=lag), loop.start(model, s, max(3, 1 + ticks))
        return s, loop.start(model, s)

    sample = jax.jit(new)
    validate = jax.jit(lambda p: measure.validate(model, valid, p, a.method))
    writer = EventFileWriter(str(out))
    history = out / "history.jsonl"
    best = float("inf")
    period = task.LENGTH // T
    for i in range(a.steps + 1):
        if i % a.check == 0 or i == a.steps or i == 1:
            actor = params if pathwise else params[0]
            result = jax.device_get(validate(actor))
            report(
                writer,
                history,
                i,
                dict(**result, seconds=time.monotonic() - start_time),
                "validation",
            )
            loss = float(result["error"] + task.ERROR * (1 - result["success"]))
            if loss < best:
                best = loss
                net.save(out / "best.npz", a.method, actor)
                (out / "best.json").write_text(json.dumps(dict(step=i, loss=loss)) + "\n")
        if i == a.steps:
            break
        if i % period == 0:
            s, initial = sample(jax.random.fold_in(keys[2], i // period))
            x = initial
        params, mom, x, stats = update(
            params, mom, x, s, initial, jax.random.fold_in(keys[3], i), j.asarray(i / a.steps)
        )
        if i == 0 or (i + 1) % min(a.check, 16) == 0 or i == a.steps - 1:
            report(writer, history, i + 1, stats, "train")
    writer.close()
