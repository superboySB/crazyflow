"""BPTT curriculum on the last 620 ms before contact, all six roles share weights."""

import json
import shutil
import time

import jax
import jax.numpy as j
import numpy as np
import optax

from . import plant as cf
from . import policy as pi


def serve_goal(p, ball, time):
    incoming = pi.G * time
    pos = ball + 0.5 * incoming * time
    dest = j.broadcast_to(j.array([-3.9, 0.0, 1.7]), pos.shape)
    return pi.impact(p, pos, incoming, dest, 1.5)


def sample(p, key, n):
    rand = jax.random.uniform(key, (n, 31), minval=-1.0, maxval=1.0)
    serve = rand[:, :1] < -0.3
    z = j.array([0.0, 0.0, 1.0])
    origin = j.array([6.0, 0.0, 1.9])
    initial = origin + z * rand[:, 1:2] * 0.1
    ball = j.array([6.0, 0.0, 4.9]) + 0.1 * rand[:, 2:5] * j.array([0.0, 1.0, 1.0])
    goal = serve_goal(p, ball, pi.WINDOW * cf.DT)
    # For subsequent touches train over a continuum of incoming directions and speeds.
    tilt = rand[:, 5:7] * 0.67
    nrm = pi.unit(j.concatenate((tilt, j.ones((n, 1))), -1))
    vn = 1.35 + rand[:, 7:8] * 1.65
    delta = rand[:, 8:11] * j.array([0.32, 0.32, 0.24]) + vn * nrm * 0.19
    generic = j.concatenate((initial + delta, nrm, vn), -1)
    goal = j.where(serve, goal, generic)
    # Rotate one half of every batch into the opposite team's frame.
    sign = j.where(rand[:, 25:26] > 0, 1.0, -1.0)
    mirror = j.concatenate((sign, sign, j.ones_like(sign)), -1)
    goal = goal * j.concatenate((mirror, mirror, j.ones_like(sign)), -1)
    initial = initial * mirror
    scale = j.where(serve, 0.1, 0.19)
    rpy = rand[:, 11:14] * scale
    rpy = rpy.at[:, 2].add(j.where(sign[:, 0] < 0, j.pi, 0.0))
    vel = j.where(serve, 0.1 * rand[:, 14:17], 0.5 * rand[:, 14:17] + 0.6 * delta * mirror)
    rates = rand[:, 17:20] * scale
    x = cf.initialize(p, initial, rpy, vel, rates)
    domain = j.array([1.0, 1.0, 0.0, 0.0, 0.0]) + rand[:, 20:25] * j.array(
        [0.035, 0.08, 0.2, 0.2, 0.12]
    )
    return x, domain, goal, serve[:, 0]


def loss(p, params, batch):
    initial, domain, goal, serve = batch

    def step(x, i):
        t = j.full_like(x[:, :1], (pi.WINDOW - i) * cf.DT)
        u = pi.act(p, params, x, goal, t)
        return cf.advance(p, domain, x, u), u

    x, actions = jax.lax.scan(step, initial, j.arange(pi.WINDOW))
    n = cf.axes(x)[..., 2]
    position = pi.norm(goal[:, :3] - x[:, :3])[:, 0]
    tilt = pi.norm(goal[:, 3:6] - n)[:, 0]
    speed = j.abs(goal[:, 6] - pi.dot(x[:, 7:10], n)[:, 0])
    close = (position < 0.12) & (speed < 0.2) & (tilt < 0.025)
    velocity = pi.norm(x[:, 7:10])[:, 0]
    score = 5 * position + 9 * tilt + speed
    smooth = j.diff(actions, axis=0) * j.array([1.0, 1.0, 1.0, 0.05])
    cost = score.mean() + 0.06 * (smooth**2).mean() + 0.001 * (velocity**2).mean()
    stats = dict(
        loss=cost,
        position=position.mean(),
        speed=speed.mean(),
        tilt=tilt.mean(),
        serve=j.sum(close & serve) / j.maximum(serve.sum(), 1),
        rally=j.sum(close & ~serve) / j.maximum((~serve).sum(), 1),
    )
    return cost, stats


def save(path, params):
    np.savez(
        path,
        **{
            f"{k}{i}": np.asarray(a)
            for i, layer in enumerate(params)
            for k, a in zip(("w", "b"), layer)
        },
    )


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return [(j.asarray(data[f"w{i}"]), j.asarray(data[f"b{i}"])) for i in range(3)]


def train(p, args):
    from tensorboard.compat.proto.event_pb2 import Event
    from tensorboard.compat.proto.summary_pb2 import Summary
    from tensorboard.summary.writer.event_file_writer import EventFileWriter

    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2, default=str) + "\n")
    shutil.copyfile(args.model_params, out / "vehicle.toml")
    shutil.copyfile(args.controller_params, out / "controller.toml")
    writer = EventFileWriter(str(out / "tensorboard"))
    key = jax.random.key(args.seed)
    params = pi.init(key)
    schedule = optax.cosine_decay_schedule(args.lr, args.iterations, alpha=0.015)
    optim = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(schedule))
    state = optim.init(params)

    @jax.jit
    def update(params, state, key):
        batch = sample(p, key, args.batch)
        (_, stats), grad = jax.value_and_grad(loss, argnums=1, has_aux=True)(p, params, batch)
        delta, state = optim.update(grad, state, params)
        stats["grad"] = optax.global_norm(grad)
        return optax.apply_updates(params, delta), state, stats

    @jax.jit
    def validate(params):
        _, metrics = loss(p, params, sample(p, jax.random.key(17315), args.batch))
        return metrics

    def record(prefix, data, step):
        values = {k: float(v) for k, v in data.items()}
        if not np.isfinite(list(values.values())).all():
            raise RuntimeError(f"Non-finite stats at {step}: {values}")
        summary = Summary(
            value=[Summary.Value(tag=f"{prefix}/{k}", simple_value=v) for k, v in values.items()]
        )
        writer.add_event(Event(wall_time=time.time(), step=step, summary=summary))
        return values

    print(jax.devices(), flush=True)
    best = np.inf
    start = time.time()
    try:
        for i in range(args.iterations + 1):
            if i > 0:
                params, state, stats = update(params, state, jax.random.fold_in(key, i))
                if i % 10 == 0 or i < 10:
                    record("train", stats, i)
            if i % args.validate == 0 or i == args.iterations or i in (1, 5, 10):
                val = record("validation", validate(params), i)
                if val["loss"] < best:
                    best = val["loss"]
                    save(out / "best.npz", params)
                    (out / "selection.json").write_text(
                        json.dumps(dict(step=i, **val), indent=2) + "\n"
                    )
                writer.flush()
                print(
                    f"{time.time() - start:.1f}s {i} "
                    + " ".join(f"{k}={v:.5f}" for k, v in val.items()),
                    flush=True,
                )
        (out / "training.json").write_text(
            json.dumps(
                dict(
                    steps=args.iterations,
                    seconds=time.time() - start,
                    device=jax.devices()[0].device_kind,
                    physical_steps=args.iterations * args.batch * pi.WINDOW * cf.SUBSTEPS,
                ),
                indent=2,
            )
            + "\n"
        )
    finally:
        writer.close()
