"""Asymmetric recurrent PPO, privileged residual PPO and online DAgger for body rates.

Only the teacher and the PPO value functions can read the simulator state.
Each RGB actor starts with an empty GRU memory and receives optical features,
measured roll and pitch and the previously executed command. The PPO rollout
is detached before replay. Backpropagation through the GRU is restricted to
the stored observation sequence of each complete flight.
"""

import argparse
import hashlib
import json
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import physics as ph
from . import policy as net
from . import task, vision
from .tb import log_record
from .train import FIELDS, VALID_SEED, optimizer, update, validation

type Array = jax.Array
type Params = net.Params
type Flight = tuple[Array, Array, Array]
type TrainState = tuple[Params, optax.OptState, Params, optax.OptState]
type Chunk = Callable[[TrainState, Array], tuple[TrainState, Array]]


class Batch(NamedTuple):
    """Time-major, detached rollout for likelihood ratios or imitation."""

    obs: Array
    privileged: Array
    draw: Array
    reward: Array
    target: Array
    weight: Array


def _mlp_init(key: Array, n: int, outputs: int) -> Params:
    p = {}
    for i, (k, a, b) in enumerate(
        zip(jax.random.split(key, 3), (n, 128, 128), (128, 128, outputs), strict=True)
    ):
        scale = 0.02 if i == 2 else 1.0
        p[f"w{i}"] = jax.random.normal(k, (a, b)) * (scale / math.sqrt(a))
        p[f"b{i}"] = jnp.zeros(b)
    return p


def _mlp(p: Params, x: Array) -> Array:
    for i in range(2):
        x = jax.nn.elu(x @ p[f"w{i}"] + p[f"b{i}"])
    return x @ p["w2"] + p["b2"]


def _state(x: Array, prev: Array, s: task.Scene, i: Array) -> Array:
    """Pack privileged state and reference features for the teacher and critic."""
    r = s.ref[i]
    domain = s.disturbances[i, 0]
    phase = jnp.broadcast_to((i - 20.0) / 10.0, (len(x), 1))
    return jnp.concatenate(
        (
            12 * (x[:, :3] - r[:, :3]),
            2 * (x[:, 7:10] - r[:, 3:6]),
            3 * (ph.angles(x) - r[:, 6:8]),
            x[:, 3:7],
            x[:, 10:13] * 0.4,
            (x[:, 13:] - 16000) / 4000,
            (prev - ph.NEUTRAL) / net.RATE_SCALE,
            r[:, :3],
            r[:, 3:6],
            r[:, 6:8] * 2,
            s.roll[:, None] * 2,
            phase,
            jnp.exp(-6 * phase**2),
            (domain[:, :2] - 1) * 6,
            domain[:, 2:],
            (s.ref[jnp.minimum(i + 2, task.N), :, 6:8] - r[:, 6:8]) * 5,
        ),
        -1,
    )


def _prior(x: Array, prev: Array, s: task.Scene, i: Array) -> Array:
    """Lead the servos along the privileged reference with fixed, tuned gains."""
    r = s.ref[i]
    # Hold the last waypoint when the preview extends beyond the reference.
    r1 = s.ref[i + 1]
    r2 = s.ref[jnp.minimum(i + 2, task.N)]
    r3 = s.ref[jnp.minimum(i + 3, task.N)]
    ep = r[:, :3] - x[:, :3]
    ev = r[:, 3:6] - x[:, 7:10]
    d = s.disturbances[i, 0]
    wind = d[:, 2:] * d[:, :1]
    # Fade lateral correction before the opening. Collective alone can still
    # correct the narrow-axis error while keeping the projected box level.
    fade = 1 - jnp.exp(-0.5 * ((r[:, :1] + 0.22) / 0.245) ** 2)
    xy = (1.05 * ep[:, :2] + 0.56 * ev[:, :2] - wind[:, :2] / 9.81) * fade
    tilt = jnp.stack((-xy[:, 1], xy[:, 0]), -1)
    rp = ph.angles(x)
    goal = r1[:, 6:8] + tilt
    # The planner clips tilt at 30 degrees. Restore the missing roll near
    # transit without clipping the teacher's actual rate commands.
    extra = s.roll - jnp.clip(s.roll, -jnp.pi / 6, jnp.pi / 6)
    correction = (1.045 * extra - 0.025 * s.roll) * jnp.exp(-0.5 * ((i - 19.0) / 2) ** 2)
    goal = goal.at[:, 0].add(correction)
    feedforward = (r3[:, 6:8] - r1[:, 6:8]) / (2 * ph.DT)
    feedforward += 0.305 * (r3[:, 6:8] - 2 * r2[:, 6:8] + r1[:, 6:8]) / ph.DT
    w = 1.09 * feedforward + 8.5 * (goal - rp) - 0.4 * x[:, 10:12] - 0.16 * prev[:, :2]
    yaw = -w[:, 1] * jnp.sin(rp[:, 0]) - 3 * x[:, 5]
    w = w.at[:, 1].multiply(jnp.cos(rp[:, 0]))
    slope = jnp.tan(s.roll)
    z = 1.6 * (ep[:, 2] - slope * ep[:, 1]) + 0.97 * (ev[:, 2] - slope * ev[:, 1])
    z -= (wind[:, 2] - slope * wind[:, 1]) * ph.MASS / ph.MAX_THRUST
    force = r2[:, 9] + z + 0.06 * (r3[:, 9] - r1[:, 9]) - 0.015 * s.roll**2
    return jnp.concatenate((w, yaw[:, None], (force / d[:, 1])[:, None]), -1)


def _command(normalized: Array) -> Array:
    return net.OFFSET + net.RATE_SCALE * jnp.clip(normalized, -1.0, 1.0)


def _expert(base: Array, residual: Array) -> Array:
    normalized = (base - net.OFFSET) / net.RATE_SCALE
    return _command(normalized + residual * jnp.array([0.24, 0.24, 0.10, 0.22]))


def _camera(x: Array, prev: Array, s: task.Scene, i: Array) -> Array:
    rgb = vision.render(x[:, :3], ph.rotation(x), s.roll, s.half, s.sensor_keys[i], augment=True)
    return net._inputs(vision.features(rgb), ph.angles(x), prev, rate=True)


def _reward(y: Array, ticks: Array, prev: Array, u: Array, s: task.Scene, i: Array) -> Array:
    r = s.ref[i + 1]
    pos = y[:, :3] - r[:, :3]
    vel = y[:, 7:10] - r[:, 3:6]
    rp = ph.angles(y) - r[:, 6:8]
    local = (task.frame(s.roll) @ pos[..., None])[..., 0]
    near = jnp.exp(-0.5 * ((i + 1 - 20.0) / 2.3) ** 2)
    track = 24 * jnp.sum(pos**2, -1) + 0.45 * jnp.sum(vel**2, -1) + 1.8 * jnp.sum(rp**2, -1)
    track += 0.045 * jnp.sum(((u - prev) / net.RATE_SCALE) ** 2, -1) + 0.001 * jnp.sum(
        y[:, 10:13] ** 2, -1
    )
    gate = (
        2000 * local[:, 2] ** 2
        + 125 * local[:, 1] ** 2
        + 20 * local[:, 0] ** 2
        + 12 * jnp.sum(rp**2, -1)
    )
    overlap, margin = task.geometry(ticks, s.roll, s.half)
    worst = jnp.min(jnp.where(overlap, margin, 1.0), 0)
    hit = jax.nn.relu(0.003 - worst) / 0.009
    return -jnp.log1p(2 * track + near * gate) - 0.55 * jnp.log1p(hit**2)


def _collect(
    p: Params,
    expert: Params | None,
    s: task.Scene,
    eps: Array,
    sigma: Array,
    masks: Array,
    privileged: bool,
) -> Batch:
    """Collect Gaussian draws before actuator clipping or relabel DAgger visits."""
    n = len(s.initial)
    h0 = jnp.zeros((n, 0)) if privileged else net.empty_history(p, n)
    initial = s.initial, jnp.broadcast_to(ph.NEUTRAL, (n, 4)), h0

    def step(c: Flight, i: Array) -> tuple[Flight, Batch]:
        x, prev, h = c
        state = _state(x, prev, s, i)
        if privileged:
            obs = state
            mu = jnp.tanh(_mlp(p, state))
        else:
            obs = _camera(x, prev, s, i)
            mu, h = net._forward(p, obs, h)
        draw = mu + sigma * eps[i]
        action = _expert(_prior(x, prev, s, i), draw) if privileged else _command(draw)
        if expert is not None:
            label = _expert(_prior(x, prev, s, i), jnp.tanh(_mlp(expert, state)))
            action = jnp.where(masks[i], label, action)
            target = (label - net.OFFSET) / net.RATE_SCALE
        else:
            target = jnp.zeros_like(draw)
        y, ticks = ph.step(x, prev, action, s.disturbances[i], rate=True)
        reward = _reward(y, ticks, prev, action, s, i)
        weight = 0.4 + 2 * jnp.exp(-0.5 * ((x[:, 0] + 0.30) / 0.5) ** 2)
        return (y, action, h), Batch(obs, state, draw, reward, target, weight)

    path = jax.lax.scan(step, initial, jnp.arange(task.N))[1]
    return jax.tree.map(jax.lax.stop_gradient, path)


def _replay(p: Params, obs: Array) -> Array:
    def body(h: Array, x: Array) -> tuple[Array, Array]:
        mu, h = net._forward(p, x, h)
        return h, mu

    return jax.lax.scan(body, net.empty_history(p, obs.shape[1]), obs)[1]


def _gae(rewards: Array, values: Array) -> Array:
    """Compute finite-horizon GAE with a zero bootstrap at the last decision."""
    following = jnp.concatenate((values[1:], jnp.zeros_like(values[:1])))
    delta = rewards + 0.99 * following - values

    def body(a: Array, d: Array) -> tuple[Array, Array]:
        a = d + 0.99 * 0.95 * a
        return a, a

    return jax.lax.scan(body, jnp.zeros_like(values[0]), delta, reverse=True)[1]


def _critic(v: Params, x: Array, target: Array) -> Array:
    return jnp.mean((_mlp(v, x)[..., 0] - target) ** 2)


def _make(
    a: argparse.Namespace, p: Params, teacher: Params | None, v: Params
) -> tuple[TrainState, Chunk]:
    privileged = a.method == "teacher"
    dagger = teacher is not None
    tx = optimizer(a.lr, a.steps * a.epochs * a.minibatches)
    vtx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(0.0008))
    initial = p, tx.init(p), v, vtx.init(v)
    key = jax.random.key(a.seed)

    def one(c: TrainState, index: Array) -> tuple[TrainState, Array]:
        k, noise, choice, order = jax.random.split(jax.random.fold_in(key, index), 4)
        progress = (index - 1) / a.steps
        height, domain = a.height, a.domain
        if a.height_min is not None or a.domain_min is not None:
            k, h, d = jax.random.split(k, 3)
            if a.height_min is not None:
                height = jax.random.uniform(h, (a.batch,), minval=a.height_min, maxval=a.height)
            if a.domain_min is not None:
                domain = jax.random.uniform(d, (a.batch, 1), minval=a.domain_min, maxval=a.domain)
        s = task.sample(k, a.batch, height=height, domain=domain, max_roll=a.max_roll)
        eps = jax.random.normal(noise, (task.N, a.batch, 4))
        beta = jnp.maximum(0.0, 1 - progress / 0.75) ** 2 if dagger else 0.0
        mask = jax.random.uniform(choice, (task.N, a.batch, 1)) < beta
        sigma = a.noise * (1 - 0.85 * progress) * jnp.array([1.0, 1.0, 0.25, 0.65])
        path = _collect(c[0], teacher, s, eps, sigma, mask, privileged)
        if not dagger:
            val = _mlp(c[2], path.privileged)[..., 0]
            adv = _gae(path.reward, val)
            target = val + adv
            baseline = adv.mean(1, keepdims=True) if a.batch > 1 else adv.mean()
            adv = (adv - baseline) / jnp.maximum(adv.std(), 1.0e-5)
            old = -0.5 * jnp.sum(eps**2, -1)
        # Shuffle entire flights so that each recurrent likelihood is evaluated
        # from a reset GRU using the commands actually sent to the motors.
        ids = jax.vmap(lambda q: jax.random.permutation(q, a.batch))(
            jax.random.split(order, a.epochs)
        )
        ids = ids.reshape(-1, a.batch // a.minibatches)

        def mini(c: TrainState, idx: Array) -> tuple[TrainState, Array]:
            actor, opt, critic, vopt = c
            obs = path.obs[:, idx]

            def loss(params: Params) -> tuple[Array, Array]:
                mu = jnp.tanh(_mlp(params, obs)) if privileged else _replay(params, obs)
                if dagger:
                    error = mu - path.target[:, idx]
                    w = path.weight[:, idx]
                    value = (
                        jnp.sum(w * jnp.sum(error**2 * jnp.array([1.0, 1.0, 0.2, 2.0]), -1))
                        / w.sum()
                    )
                    return value, jnp.abs(error).mean()
                # The fixed Gaussian scale is the same throughout these epochs.
                # Its density normalization cancels in the PPO likelihood ratio.
                diff = (path.draw[:, idx] - mu) / sigma
                logratio = -0.5 * jnp.sum(diff**2, -1) - old[:, idx]
                ratio = jnp.exp(jnp.minimum(logratio, 10.0))
                clipped = jnp.clip(ratio, 0.8, 1.2)
                return -jnp.minimum(ratio * adv[:, idx], clipped * adv[:, idx]).mean(), (
                    ratio - 1 - logratio
                ).mean()

            (obj, aux), grad = jax.value_and_grad(loss, has_aux=True)(actor)
            if dagger:
                vl = jnp.array(0.0)
            else:
                vl, vg = jax.value_and_grad(_critic)(
                    critic, path.privileged[:, idx], target[:, idx]
                )
                critic, vopt = update(vtx, critic, vopt, vg)
            return (*update(tx, actor, opt, grad), critic, vopt), jnp.array([obj, aux, vl])

        c, metrics = jax.lax.scan(mini, c, ids)
        return c, jnp.array([*metrics.mean(0), path.reward.mean(), beta])

    return initial, jax.jit(lambda c, indices: jax.lax.scan(one, c, indices))


def teacher_rollout(p: Params, s: task.Scene) -> Array:
    """Run deterministic privileged PPO and retain all physics ticks."""

    def body(c: tuple[Array, Array], i: Array) -> tuple[tuple[Array, Array], Array]:
        x, prev = c
        cmd = _expert(_prior(x, prev, s, i), jnp.tanh(_mlp(p, _state(x, prev, s, i))))
        y, ticks = ph.step(x, prev, cmd, s.disturbances[i], rate=True)
        return (y, cmd), ticks

    init = s.initial, jnp.broadcast_to(ph.NEUTRAL, (len(s.initial), 4))
    return jax.lax.scan(body, init, jnp.arange(task.N))[1]


def _validation(p: Params, a: argparse.Namespace) -> Array:
    if a.method != "teacher":
        return validation(p, a.val_batch, max_roll=a.max_roll)

    def one(hd: Array) -> Array:
        s = task.sample(
            jax.random.key(VALID_SEED), a.val_batch, height=hd[0], domain=hd[1], max_roll=a.max_roll
        )
        ticks = teacher_rollout(p, s)
        marks = task.assess(ticks, s)
        states = ticks.reshape((-1, a.val_batch, 17))
        gate = states[jnp.argmin(jnp.abs(states[..., 0]), 0), jnp.arange(a.val_batch)]
        steep = jnp.abs(s.roll) > jnp.pi / 9
        margin = jnp.where(jnp.isfinite(marks["margin"]), marks["margin"], -0.2)
        err = ((states[ph.TICKS - 1 :: ph.TICKS, :, :3] - s.ref[1:, :, :3]) ** 2).sum(-1).mean()
        return jnp.array(
            [
                marks["success"].mean(),
                (marks["success"] & steep).sum() / jnp.maximum(steep.sum(), 1),
                1000 * margin.mean(),
                jnp.rad2deg(jnp.abs(ph.angles(gate)[:, 0] - s.roll)).mean(),
                err,
                marks["collision"].mean(),
                marks["passed"].mean(),
            ]
        )

    metrics = jax.lax.map(
        one,
        jnp.array([[task.HEIGHT, 1.0], [0.05, 1.0], [0.22 * 0.04 / 0.13, 1.0], [task.HEIGHT, 1.5]]),
    )
    return jnp.concatenate((metrics[:, 0], metrics[0, 1:]))


def load_teacher(path: str | Path) -> Params:
    """Load the rate residual MLP separately from the RGB checkpoint format."""
    with np.load(path, allow_pickle=False) as data:
        if str(data["kind"]) != "teacher_rate":
            raise ValueError("Expected a body-rate PPO teacher")
        return {k: jnp.asarray(data[k]) for k in data.files if k != "kind"}


def train(a: argparse.Namespace) -> None:
    """Optimize one route on a single device and export the deterministic actor."""
    teacher = load_teacher(a.teacher) if a.method == "dagger" else None
    key = jax.random.key(a.seed)

    def dims(k: Array) -> Array:
        scene = task.sample(k, 2)
        return _state(scene.initial, jnp.broadcast_to(ph.NEUTRAL, (2, 4)), scene, jnp.array(0))

    n = jax.eval_shape(dims, key).shape[-1]
    if a.method == "teacher":
        p = load_teacher(a.init) if a.init else _mlp_init(key, n, 4)
    else:
        p = net.load_policy(a.init) if a.init else net.init_rate(key)
        if net.control_name(p) != "rate":
            raise ValueError("Expected an RGB body-rate policy")
    v = _mlp_init(jax.random.key(a.seed + 1), n, 1)
    state, chunk = _make(a, p, teacher, v)
    validate = jax.jit(lambda p: _validation(p, a))
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    cfg = {
        **vars(a),
        "control": "rate",
        "obs": "privileged" if a.method == "teacher" else "rgb",
        "device": jax.devices()[0].device_kind,
        "jax": jax.__version__,
        "validation_seed": VALID_SEED,
        "update_names": [
            "actor_loss",
            "mae" if teacher else "approx_kl",
            "critic_loss",
            "reward",
            "beta",
        ],
    }
    for name in ("init", "teacher"):
        path = getattr(a, name)
        cfg[name + "_hash"] = hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else None
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print(json.dumps(cfg), flush=True)

    def save(path: Path) -> None:
        if a.method == "teacher":
            np.savez(path, kind="teacher_rate", **jax.device_get(state[0]))
        else:
            net.save(path, state[0])

    start = time.monotonic()
    best = -np.inf
    prev = 0
    for i in [0, *range(a.interval, a.steps, a.interval), a.steps]:
        values = []
        if i:
            state, metrics = chunk(state, jnp.arange(prev + 1, i + 1))
            values = np.asarray(metrics).mean(0).tolist()
            prev = i
        stats = np.asarray(validate(state[0]))
        if not np.isfinite(stats).all() or not np.isfinite(values).all():
            raise ArithmeticError("Nonfinite training metrics")
        row = dict(zip(FIELDS, map(float, stats), strict=True))
        score = float(stats[:4] @ np.array([0.72, 0.1, 0.1, 0.08]))
        score += (
            0.02 * float(stats[4])
            + 0.03 * float(np.tanh(stats[5] / 25))
            - 0.015 * float(np.tanh(stats[6] / 10))
        )
        row.update(
            step=i,
            seconds=round(time.monotonic() - start, 3),
            samples=i * a.batch * task.N,
            score=score,
            update=values,
        )
        print(json.dumps(row), flush=True)
        with (out / "curve.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        log_record(out, row, cfg)
        if score > best:
            save(out / "best.npz")
            (out / "best.json").write_text(json.dumps(row, indent=2) + "\n")
            best = score
        save(out / "last.npz")


def main() -> None:
    """Train a fresh RGB actor, a full-state teacher or an online DAgger student."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", required=True, choices=("teacher", "ppo", "dagger"))
    p.add_argument("--teacher")
    p.add_argument("--init")
    p.add_argument("--output", required=True)
    for k, v in dict(
        seed=611,
        batch=512,
        val_batch=512,
        steps=1000,
        interval=100,
        epochs=3,
        minibatches=2,
        height=task.HEIGHT,
        domain=1.0,
        max_roll=40.0,
    ).items():
        p.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    p.add_argument("--lr", type=float)
    p.add_argument("--height-min", type=float)
    p.add_argument("--domain-min", type=float)
    p.add_argument(
        "--noise", type=float, help="Initial standard deviation in normalized policy units"
    )
    a = p.parse_args()
    if a.lr is None:
        a.lr = {"teacher": 0.00035, "ppo": 0.00018, "dagger": 0.0008}[a.method]
    if a.noise is None:
        a.noise = {"teacher": 0.068, "ppo": 0.095, "dagger": 0.012}[a.method]
    if (
        min(a.batch, a.steps, a.interval, a.epochs, a.val_batch, a.minibatches, a.lr, a.noise) <= 0
        or a.batch % a.minibatches
    ):
        p.error("positive settings and batch divisible by minibatches required")
    if (a.method == "dagger") != bool(a.teacher):
        p.error("--teacher is required only for dagger")
    if a.height <= 0 or a.domain < 0 or not 0 <= a.max_roll <= 90:
        p.error("expected positive height, nonnegative domain and roll between 0 and 90")
    if (a.height_min is not None and not 0 < a.height_min <= a.height) or (
        a.domain_min is not None and not 0 <= a.domain_min <= a.domain
    ):
        p.error("invalid height or domain range")
    train(a)


if __name__ == "__main__":
    main()
