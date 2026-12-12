"""Controlled JEPA auxiliary on the steepest RGB/attitude specialist at 150ad40."""

import argparse
import hashlib
import json
import math
import time
import tomllib
from collections.abc import Callable
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import Array

from zuanfeng import bundle, physics, policy, task, train, vision
from zuanfeng.rollout import Trace, rollout

SOURCE = Path("assets/comparison.npz")
STOP = jax.lax.stop_gradient
Params = policy.Params
Triple = tuple[Array, Array, Array]
Head = tuple[Array, Array, Array, Array]
State = tuple[Params, optax.OptState, Params, Head, optax.OptState]
Initializer = Callable[[Params, int], State]
Chunk = Callable[[State, Array, Array, Array], tuple[State, Array]]


def scene(key: Array, n: int, training: bool) -> task.Scene:
    """Generate an isolated high-roll training or evaluation batch."""
    k, d, h = jax.random.split(key, 3)
    if training:
        height = jax.random.uniform(h, (n,), minval=0.0535, maxval=0.0555)
        domain = jax.random.uniform(d, (n, 1), minval=0.94, maxval=1.24)
    else:
        height, domain = task.HEIGHT, 1.0
    return task.sample(k, n, min_roll=65, max_roll=70, domain=domain, height=height)


def record(actor: Params, scene: task.Scene) -> tuple[Trace, Array, Array]:
    """Match rollout(stable_grad=True, augment=False) and retain the observed 14-vectors."""
    batch = len(scene.initial)

    def sense(x: Array, last: Array, memory: Array, i: Array) -> Triple:
        camera = jnp.where(x[:, 0:1] < -0.27, x, STOP(x))
        image = vision.render(
            camera[:, :3], physics.rotation(camera), scene.roll, scene.half, scene.sensor_keys[i]
        )
        obs = policy._inputs(vision.features(image), physics.angles(x), last)
        action, memory = policy._act(actor, obs, memory)
        return action, memory, obs

    act = jax.checkpoint(sense, prevent_cse=False)

    def step(carry: Triple, i: Array) -> tuple[Triple, tuple[Trace, Array, Array]]:
        x, last, memory = carry
        action, memory, obs = act(x, last, memory, i)
        y, ticks = physics.step(x, last, action, scene.disturbances[i])
        cost = task.cost(y, scene.ref[i + 1], scene.roll, action, last, i)
        return (y, action, memory), (Trace(cost, ticks), STOP(obs), STOP(action))

    prev = jnp.broadcast_to(physics.NEUTRAL, (batch, 4))
    init = (scene.initial, prev, policy.empty_history(actor, batch))
    return jax.lax.scan(step, init, jnp.arange(task.N))[1]


def encode(actor: Params, observations: Array) -> Array:
    """Replay identical detached observations, preventing auxiliary gradients via flight."""

    def step(h: Array, obs: Array) -> tuple[Array, Array]:
        _, h = policy._forward(actor, obs, h)
        return h, h

    init = policy.empty_history(actor, observations.shape[1])
    return jax.lax.scan(step, init, observations)[1]


def predict(head: Head, h: Array, action: Array) -> Array:
    """Predict the next GRU state with an action-conditioned residual."""
    norm = (action - policy.OFFSET) / policy.ACRO_SCALE
    x = jnp.concatenate([h, norm], -1)
    w1, b1, w2, b2 = head
    return h + jax.nn.elu(x @ w1 + b1) @ w2 + b2


def errors(head: Head, h: Array, actions: Array, weight: float | Array) -> tuple[Array, Array]:
    """Return residual and persistence errors on all 31 transitions."""
    # The predictor always learns. Only scale the path to the encoder.
    src = h[:-1]
    src = STOP(src) + weight * (src - STOP(src))
    pred = predict(head, src, actions[:-1])
    return jnp.mean((pred - STOP(h[1:])) ** 2), jnp.mean((h[:-1] - h[1:]) ** 2)


def make_update(args: argparse.Namespace) -> tuple[Initializer, Chunk]:
    """Return a common initialization and a compiled chunk of training steps."""
    cfg = tomllib.loads(Path("config/training.toml").read_text())["speed4"]
    # Match the high-angle af weights, with smaller fixed budget and a steeper interval.
    cfg.update(
        batch=args.batch,
        steps=args.steps,
        lr=2.7e-5,
        tracking=0.000095,
        edge=0.0,
        lat=26.0,
        vx=2.87,
        vpen=0.077,
        angle=12.0,
        rates=0.005,
        speed=2.3,
        center=1900.0,
        delta=0.069,
        clearance=0.23,
        reserve=0.0015,
        heading_penalty=1.75,
        recovery=0.3,
    )
    a = argparse.Namespace(**cfg)
    actor_tx = train.optimizer(a.lr, a.steps)
    head_tx = optax.adam(0.002)

    def init(actor: Params, seed: int) -> State:
        h = actor["recurrent_w"].shape[0]
        k1, k2 = jax.random.split(jax.random.key(seed + 10000))
        head = (
            jax.random.normal(k1, (h + 4, h)) / math.sqrt(h + 4),
            jnp.zeros(h),
            0.01 * jax.random.normal(k2, (h, h)) / math.sqrt(h),
            jnp.zeros(h),
        )
        return actor, actor_tx.init(actor), actor, head, head_tx.init(head)

    def objective(actor: Params, head: Head, s: task.Scene, weight: Array) -> tuple[Array, Triple]:
        tr, obs, actions = record(actor, s)
        control, _ = train.crossing_loss(tr, s, a)
        pred, copy = errors(head, encode(actor, obs), actions, weight)
        return control + pred, (control, pred, copy)

    @jax.jit
    def run(carry: State, key: Array, weight: Array, start: Array) -> tuple[State, Array]:
        def step(carry: State, i: Array) -> tuple[State, Array]:
            actor, opt, avg, head, hopt = carry
            s = scene(jax.random.fold_in(key, i), args.batch, True)
            (_, terms), (g, gh) = jax.value_and_grad(objective, (0, 1), has_aux=True)(
                actor, head, s, weight
            )
            new, opt = train.update(actor_tx, actor, opt, g)
            new = {
                name: val
                if name.startswith(("acro", "fuse", "hidden"))
                else actor[name] + a.wide * (val - actor[name])
                for name, val in new.items()
            }
            avg = jax.tree.map(lambda x, y: x + (y - x) * (1 - a.ema), avg, new)
            head, hopt = train.update(head_tx, head, hopt, gh)
            return (new, opt, avg, head, hopt), jnp.array([*terms, optax.global_norm(g)])

        return jax.lax.scan(step, carry, start + 1 + jnp.arange(args.chunk))

    return init, run


@jax.jit
def closed_loop(actor: Params, key: Array) -> Array:
    """Use the branch’s unmodified rollout and success criterion."""
    s = scene(key, 128, False)
    tr = rollout(actor, s)
    return task.assess(tr.ticks, s)["success"]


@jax.jit
def probe_data(actor: Params, key: Array) -> Triple:
    """Record inputs, actions and pre-action labels from the initial specialist."""
    s = scene(key, 128, False)
    tr, obs, actions = record(actor, s)
    state = jnp.concatenate([s.initial[None], tr.ticks[:-1, -1]], axis=0)
    narrow = (task.frame(s.roll) @ state[..., :3, None])[..., 2, 0] * 1000
    return obs, actions, narrow


@jax.jit
def representations(actor: Params, head: Head, obs: Array, actions: Array) -> tuple[Array, Array]:
    """Evaluate frozen hidden states and their predictive errors."""
    h = encode(actor, obs)
    return h, jnp.array(errors(head, h, actions, 1.0))


def probe(actor: Params, head: Head, data: Triple) -> dict[str, float]:
    """Fit a ridge readout on the same reference trajectories for all frozen actors."""
    obs, actions, y = data
    h, loss = representations(actor, head, obs, actions)
    # Approach window: h_t is causal, target is signed narrow-axis position at t.
    x = np.asarray(h[8:16], dtype=np.float64)
    y = np.asarray(y[8:16], dtype=np.float64)

    def flatten(v: np.ndarray) -> np.ndarray:
        return v.reshape((-1, *v.shape[2:]))

    fit, test = flatten(x[:, :256]), flatten(x[:, 256:])
    target, true = flatten(y[:, :256]), flatten(y[:, 256:])
    mean = fit.mean(axis=0)
    center = fit - mean
    w = np.linalg.solve(
        center.T @ center + 0.01 * np.eye(x.shape[-1]), center.T @ (target - target.mean())
    )
    residual = true - ((test - mean) @ w + target.mean())
    full = flatten(np.asarray(h[:, 256:], dtype=np.float64))
    cov = np.cov(full.T, bias=True)
    relative = cov / max(1e-6, np.mean(full**2))
    capacity = np.linalg.slogdet(np.eye(x.shape[-1]) + 9 * relative)[1] / (x.shape[-1] * np.log(10))
    return dict(
        rmse_mm=float(np.sqrt((residual**2).mean())),
        r2=float(1 - (residual**2).mean() / true.var()),
        excitation=float(capacity),
        prediction_over_copy=float(loss[0] / loss[1]),
    )


def main() -> None:
    """Run all paired trials or reload a single exported specialist."""
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--checkpoint", type=Path, help="Re-evaluate an exported single specialist")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--chunk", type=int, default=50)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--seeds", type=int, nargs="+", default=[821, 822, 823, 824, 825])
    p.add_argument("--weights", type=float, nargs="+", default=[0.0, 1.0, 10.0])
    p.add_argument("--eval-batches", type=int, default=32)
    p.add_argument("--eval-seed", type=int, default=914870)
    p.add_argument("--probe-seed", type=int, default=315802)
    a = p.parse_args()
    if min(a.steps, a.chunk, a.batch, a.eval_batches) <= 0 or a.steps % a.chunk:
        p.error("Use positive sizes and steps divisible by chunk")
    if a.weights[0] != 0:
        p.error("Run the zero-weight control first for each seed")

    def evaluate(p: Params) -> np.ndarray:
        return np.concatenate(
            [
                np.asarray(closed_loop(p, jax.random.key(a.eval_seed + k)))
                for k in range(a.eval_batches)
            ]
        )

    if a.checkpoint:
        actor = policy.load_policy(a.checkpoint)
        if policy.control_name(actor) != "attitude80":
            p.error("Choose an exported attitude80 checkpoint")
        flags = evaluate(actor)
        print(json.dumps(dict(successes=int(flags.sum()), n=int(flags.size))))
        return
    a.output.mkdir(parents=True, exist_ok=False)
    init, run = make_update(a)
    actor = jax.tree.map(jnp.asarray, bundle.extract(SOURCE, 3))
    assert policy.head_name(actor) == "acro"
    setup = dict(
        **vars(a),
        device=jax.devices()[0].device_kind,
        jax=jax.__version__,
        source_hash=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
    )
    print(json.dumps(setup, default=str))
    (a.output / "config.json").write_text(json.dumps(setup, default=str, indent=2) + "\n")

    start = time.monotonic()
    initial = evaluate(actor)
    print("initial:", int(initial.sum()), "/", initial.size)
    np.save(a.output / "initial-success.npy", initial)
    data = jax.tree.map(
        lambda *xs: jnp.concatenate(xs, axis=1),
        *[probe_data(actor, jax.random.key(a.probe_seed + i)) for i in range(4)],
    )
    rows = []
    for seed in a.seeds:
        for weight in a.weights:
            carry = init(actor, seed)
            for i in range(0, a.steps, a.chunk):
                carry, terms = run(carry, jax.random.key(seed), jnp.float32(weight), jnp.int32(i))
                metrics = np.asarray(terms)
                if not np.isfinite(metrics).all():
                    raise FloatingPointError("non-finite training metrics")
                print(
                    seed,
                    weight,
                    i + a.chunk,
                    round(time.monotonic() - start, 2),
                    "task pred copy grad",
                    metrics.mean(axis=0).tolist(),
                    "peak MiB",
                    round(
                        (jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0) / 2**20
                    ),
                )
            _, _, average, head, _ = carry
            flags = evaluate(average)
            if weight == 0.0:
                reference = flags
            tag = f"seed{seed}-weight{weight:g}"
            policy.save(a.output / f"{tag}.npz", average)
            np.save(a.output / f"{tag}-success.npy", flags)
            row = dict(
                seed=seed,
                weight=weight,
                initial=int(initial.sum()),
                n=int(flags.size),
                successes=int(flags.sum()),
                wins=int((flags & ~reference).sum()),
                losses=int((reference & ~flags).sum()),
                **probe(average, head, data),
            )
            print(json.dumps(row))
            rows.append(row)
            (a.output / "results.json").write_text(
                json.dumps(rows, indent=2, allow_nan=False) + "\n"
            )


if __name__ == "__main__":
    main()
