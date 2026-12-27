"""Train the compact 22-16-16-4 motor policy in differentiable Crazyflow."""

import argparse
import json
import time
from functools import partial
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as j
import numpy as np
import optax
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter

from . import official, plant
from .reference import eight


class Scenario(NamedTuple):
    factors: jax.Array
    wind: jax.Array
    phase: jax.Array
    period: jax.Array
    radius: jax.Array
    offset: jax.Array
    attitude: jax.Array
    latency: jax.Array
    send: jax.Array
    velocity: jax.Array


class Carry(NamedTuple):
    body: plant.Body
    hidden: jax.Array
    previous: jax.Array
    prior: plant.Body
    before: plant.Body
    tick: jax.Array
    prev2: jax.Array | None = None
    vel3: jax.Array | None = None
    vel4: jax.Array | None = None


def sample(key, n, difficulty, robust=True, nominal=False):
    z = jax.random.uniform(key, (n, 22), minval=-1.0, maxval=1.0)
    scale = difficulty if robust else 0.0
    mass = 1 + 0.07 * z[:, 0] * scale
    drag = 1 + 0.27 * z[:, 1] * scale
    up = 1 + 0.24 * z[:, 2] * scale
    down = 1 + 0.27 * z[:, 3] * scale
    f = j.stack([mass, drag, up, down], -1)
    wind = z[:, 4:7] * j.array([0.65, 0.65, 0.16]) * scale
    phase = 3.14 * z[:, 7]
    r = 1.0 + 0.24 * z[:, 8]
    period = 6.0 + 1.6 * z[:, 9]
    if nominal:
        r = j.ones_like(r)
        phase = j.zeros_like(phase)
        period = r * 6
    offset = z[:, 10:13] * j.array([0.11, 0.11, 0.07]) * difficulty
    angles = z[:, 13:16] * j.array([0.11, 0.11, 0.28]) * difficulty
    delay = (z[:, 16] > 1.0 - 0.38 * scale).astype(j.int32)
    send = (z[:, 17] > 1.0 - 0.35 * scale).astype(j.int32)
    velocity = j.where(z[:, 18] > 1.0 - 0.65 * scale, 1 + (z[:, 19] > 0).astype(j.int32), delay)
    return Scenario(f, wind, phase, period, r, offset, angles, delay, send, velocity)


def late_sample(key, n, difficulty):
    """A second curriculum includes slow rotors and up to 40 ms total state/command delay (60 ms on velocity)."""
    s = sample(key, n, 1.0, True)
    z = jax.random.uniform(jax.random.fold_in(key, 127), (n, 6))
    scale = j.clip((difficulty - 0.18) / 0.82, 0.0, 1.0)
    # Grow the delay support without exposing the lag values to the network.
    sense = (z[:, 0] > 0.42).astype(j.int32) + (z[:, 0] > 1.0 - 0.27 * scale).astype(j.int32)
    send = (z[:, 1] > 0.45).astype(j.int32) + (z[:, 1] > 1.0 - 0.25 * scale).astype(j.int32)
    velocity = j.where(z[:, 2] < 0.5, sense, j.floor(z[:, 3] * (2.99 + 2 * scale)).astype(j.int32))
    factors = s.factors.at[:, 2:].add((z[:, 4:] - 0.7) * 0.32 * scale)
    return s._replace(factors=factors, latency=sense, send=send, velocity=velocity)


def start(p, w, s, extended=False):
    body, _ = plant.initial(p, s.offset, s.attitude)
    first = Carry(
        body,
        official.reset(w, len(s.phase)).hidden,
        j.zeros_like(body.rpm),
        body,
        body,
        j.zeros_like(s.phase, dtype=j.int32),
    )

    if extended:
        return first._replace(prev2=first.previous, vel3=body.vel, vel4=body.vel)
    return first


def where(mask, a, b):
    return jax.tree_util.tree_map(
        lambda x, y: j.where(mask.reshape((len(mask),) + (1,) * (x.ndim - 1)), x, y), a, b
    )


def rollout(p, s, w, initial, body, steps, loss_z, distill, teacher, physics, hz=100):
    args = plant.physical(p, s.factors)

    def one(carry, _):
        x, h, prev, past, older, tick = carry[:6]
        t = tick * (1.0 / hz)
        ref = eight(t, s.period, s.radius, s.phase)
        measured = where(s.latency == 1, past, x)
        vel = j.where(
            (s.velocity == 2)[:, None],
            older.vel,
            j.where((s.velocity == 1)[:, None], past.vel, x.vel),
        )
        if carry.prev2 is not None:
            measured = where(s.latency == 2, older, measured)
            vel = j.where(
                (s.velocity == 4)[:, None],
                carry.vel4,
                j.where((s.velocity == 3)[:, None], carry.vel3, vel),
            )
        obs = official.observation(
            measured.pos,
            plant.attitude(measured),
            vel,
            measured.omega,
            ref[:, :3],
            ref[:, 3:],
            0.0,
            prev,
        )
        hidden, raw = official.policy(w, h, obs)
        rawsafe = j.clip(raw, -1.0, 1.0)
        act = j.where((s.send == 1)[:, None], prev, rawsafe)
        if carry.prev2 is not None:
            act = j.where((s.send == 2)[:, None], carry.prev2, act)
        wind = s.wind * (
            0.65 + 0.35 * j.sin(t[:, None] * j.array([1.7, 2.3, 2.9]) + s.phase[:, None])
        )
        y = plant.advance(args, x, plant.rpm(p, act), wind, physics // hz, physics)
        future = eight(t + 1.0 / hz, s.period, s.radius, s.phase)
        err = y.pos - future[:, :3]
        error = j.sqrt(j.sum(err**2, axis=-1) + 1e-8)
        speed = j.sqrt(j.sum((y.vel - future[:, 3:]) ** 2, axis=-1) + 1e-7)
        tilt = j.sum(y.quat[:, :2] ** 2, axis=-1)
        spin = j.sum(y.omega**2, axis=-1)
        change = j.mean((raw - prev) ** 2, -1)
        over = j.mean((raw - rawsafe) ** 2, -1)
        z = j.sqrt(err[:, 2] ** 2 + 1e-7)
        loss = (
            error
            + loss_z * z
            + 0.14 * speed
            + 0.008 * spin
            + 0.16 * tilt
            + 0.05 * y.quat[:, 2] ** 2
            + 0.15 * change
            + 0.06 * over
        )
        fail = (error > 1.2) | (y.pos[:, 2] < 0.08) | (spin > 900) | (tilt > 0.8)
        next_carry = Carry(y, hidden, rawsafe, x, past, tick + 1)
        if carry.prev2 is not None:
            next_carry = next_carry._replace(prev2=prev, vel3=older.vel, vel4=carry.vel3)
        return where(fail, initial, next_carry), (j.mean(loss), error, fail, z)

    if distill:

        def mimic(pair, _):
            c, student = pair
            x, h, prev, past, older, tick = c[:6]
            t = tick * (1.0 / hz)
            ref = eight(t, s.period, s.radius, s.phase)
            obs = official.observation(
                x.pos, plant.attitude(x), x.vel, x.omega, ref[:, :3], ref[:, 3:], 0.0, prev
            )
            h2, expert = official.policy(teacher, h, obs)
            hidden, output = official.policy(w, student, obs)
            y = plant.advance(args, x, plant.rpm(p, expert), s.wind, physics // hz, physics)
            er = j.sqrt(j.mean((output - expert) ** 2, axis=-1) + 1e-9)
            d = output - expert
            diff = d - d.mean(axis=-1, keepdims=True)
            return (Carry(y, h2, j.clip(expert, -1.0, 1.0), x, past, tick + 1), hidden), (
                j.mean(d**2 + 3 * diff**2),
                er,
            )

        (result, hh), (cost, e) = jax.lax.scan(mimic, (body, initial.hidden), None, length=steps)
        return cost.mean(), (result, dict(error=e.mean(), failure=j.array(0.0), z=j.array(0.0)))
    result, (cost, e, fail, z) = jax.lax.scan(jax.checkpoint(one), body, None, length=steps)
    return cost.mean(), (result, dict(error=e.mean(), failure=fail.mean(), z=z.mean()))


def random_init(key, template):
    keys = jax.random.split(key, len(template))
    return {
        k: (
            jax.random.normal(subkey, v.shape)
            * (0.02 if k == "output_weight" else 0.95)
            / j.sqrt(v.shape[-1])
            if v.ndim == 2
            else j.zeros_like(v)
        )
        for (k, v), subkey in zip(template.items(), keys, strict=True)
    }


def optimizer(steps, lr):
    return optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adam(optax.cosine_decay_schedule(lr, steps, alpha=0.04), eps=1e-6),
    )


def run(a):
    out = a.out
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(json.dumps(vars(a), default=str, indent=2) + "\n")
    p, _ = plant.load(a.model_params)
    if a.init == "scratch" and not a.imitate:
        from .official.weights import LAYERS

        teacher = {name: j.zeros(shape, j.float32) for name, (_, shape) in LAYERS.items()}
    else:
        teacher = official.load_weights()
    seed = jax.random.key(a.seed)
    w = teacher
    if a.init == "scratch":
        w = random_init(seed, teacher)
    elif a.init != "official":
        with np.load(a.init, allow_pickle=False) as data:
            w = {k: j.asarray(data[k]) for k in teacher}
    writer = EventFileWriter(str(out))
    start_time = time.monotonic()
    extended = a.regime == "lag"
    multirate = a.regime == "rate"
    if (extended or multirate) and a.imitate:
        raise ValueError("Start specialist training from a tracking model")
    make = jax.jit(
        lambda key, d: (
            late_sample(key, a.envs, d)
            if extended
            else sample(key, a.envs, d, a.regime != "nominal")
        )
    )
    begin = jax.jit(lambda w, s: start(p, w, s, extended))
    valid = sample(jax.random.key(16007), 256, 1.0, True)
    lagged = late_sample(jax.random.key(16009), 256, 1.0) if extended else None
    slow = sample(jax.random.key(16010), 256, 1.0, True) if multirate else None
    clean = sample(jax.random.key(16008), 32, 0.0, True, True)

    @jax.jit
    def validate(w):
        def metrics(s, late=False, hz=100):
            x = start(p, w, s, late)
            _, (_, values) = rollout(
                p, s, w, x, x, a.validation_horizon * hz // 100, 0.0, False, teacher, 500, hz
            )
            return values

        mixed = metrics(valid)
        summary = dict(
            nominal=metrics(clean)["error"],
            robust=mixed["error"],
            z=mixed["z"],
            failure=mixed["failure"],
        )

        if extended:
            hard = metrics(lagged, True)
            summary.update(lag=hard["error"], lag_fail=hard["failure"])
        if multirate:
            low = metrics(slow, hz=50)
            summary.update(
                slow=low["error"],
                slow_fail=low["failure"],
                slow_clean=metrics(clean, hz=50)["error"],
            )
        return summary

    best = float("inf")

    def phase(steps, lr, imitate):
        nonlocal w, best
        opt = optimizer(steps, lr)
        state = opt.init(w)

        def cost(w, s, x, first, hz):
            return rollout(
                p, s, w, first, x, a.horizon, a.vertical, imitate, teacher, a.physics, hz
            )

        @partial(jax.jit, static_argnames=("hz",))
        def update(w, state, s, x, first, hz):
            (loss, (y, metrics)), grad = jax.value_and_grad(cost, has_aux=True)(w, s, x, first, hz)
            norm = optax.global_norm(grad)
            updates, next_state = opt.update(grad, state, w)
            return (
                optax.apply_updates(w, updates),
                next_state,
                y,
                dict(**metrics, loss=loss, grad=norm),
            )

        prefix = "imitation" if imitate else "tracking"
        for i in range(steps + 1):
            if i == 0 or (i > 1 and (i - 1) % a.windows == 0):
                difficulty = 1.0 if imitate else min(1.0, 0.18 + 2.1 * i / steps)
                s = make(
                    jax.random.fold_in(seed, i + int(imitate) * 123456),
                    j.asarray(difficulty, j.float32),
                )
                first = x = begin(teacher if imitate else w, s)
            stats = {}
            if i:
                hz = 50 if multirate and ((i - 1) // a.windows) % 2 == 0 else 100
                w, state, x, stats = update(w, state, s, x, first, hz)
            if i % a.log == 0 or i == steps or i == 1:
                row = {k: float(v) for k, v in stats.items()}
                if not np.isfinite(list(row.values())).all():
                    raise FloatingPointError((prefix, i, row))
                if not imitate and (i % a.validate == 0 or i == steps):
                    valid_metrics = {k: float(v) for k, v in validate(w).items()}
                    score = (
                        valid_metrics["nominal"]
                        + valid_metrics["robust"]
                        + 0.65 * valid_metrics["z"]
                        + 40 * valid_metrics["failure"]
                    )
                    if extended:
                        score += valid_metrics["lag"] + 80 * valid_metrics["lag_fail"]
                    if multirate:
                        score += (
                            valid_metrics["slow"]
                            + 80 * valid_metrics["slow_fail"]
                            + valid_metrics["slow_clean"]
                        )
                    row.update({"valid/" + k: v for k, v in valid_metrics.items()})
                    row["valid/score"] = score
                    if np.isfinite(score) and score < best:
                        best = score
                        np.savez(out / "best.npz", **{k: np.asarray(v) for k, v in w.items()})
                        (out / "best.json").write_text(
                            json.dumps(dict(step=i, **valid_metrics, score=score), indent=2) + "\n"
                        )
                now = time.time()
                summary = Summary(
                    value=[
                        Summary.Value(tag=prefix + "/" + k, simple_value=v) for k, v in row.items()
                    ]
                )
                writer.add_event(
                    Event(wall_time=now, step=(i if imitate else i + a.imitate), summary=summary)
                )
                writer.flush()
                row.update(phase=prefix, step=i, seconds=round(time.monotonic() - start_time, 3))
                with (out / "scores.jsonl").open("a") as fp:
                    print(json.dumps(row, allow_nan=False), file=fp)
                print(json.dumps(row), flush=True)
        if imitate:
            np.savez(out / "imitated.npz", **{k: np.asarray(v) for k, v in w.items()})

    if a.imitate:
        phase(a.imitate, 0.003, True)
    phase(a.steps, a.lr, False)
    writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model-params", type=Path, default=Path("config/vehicle.toml"))
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--envs", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=4096)
    parser.add_argument("--windows", type=int, default=24)
    parser.add_argument("--horizon", type=int, default=50)
    parser.add_argument("--physics", type=int, choices=(500, 1000), default=500)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--log", type=int, default=32)
    parser.add_argument("--validate", type=int, default=256)
    parser.add_argument("--validation-horizon", type=int, default=1200)
    parser.add_argument("--vertical", type=float, default=0.6)
    parser.add_argument("--regime", choices=("nominal", "mixed", "lag", "rate"), default="mixed")
    parser.add_argument("--init", default="official")
    parser.add_argument("--imitate", type=int, default=0)
    run(parser.parse_args())
