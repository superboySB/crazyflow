"""Initialize a body-rate RGB GRU by imitating a frozen attitude RGB policy.

Each optimizer step generates fresh teacher flights in Crazyflow. Physics states
supply delayed rate labels only. The student acts on the RGB features, measured
roll and pitch, its own previous action and recurrent memory.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import physics as ph
from . import policy as net
from . import task, train, vision
from .tb import log_record

LR = 0.00057
VALID_BATCH = 512
type Samples = tuple[jax.Array, jax.Array, jax.Array]
type State = tuple[net.Params, optax.OptState]


def initialize(teacher: net.Params) -> net.Params:
    """Copy the GRU and halve just the roll and pitch columns of the new rate head."""
    if net.control_name(teacher) != "attitude":
        raise ValueError("Conversion requires an attitude RGB teacher")
    student = {k.replace("out_", "rate_"): v for k, v in teacher.items()}
    student["rate_w"] = student["rate_w"].at[:, :2].multiply(0.5)
    return student


def rate_targets(commands: jax.Array, ticks: jax.Array) -> jax.Array:
    """Average the attitude loop's commanded rates over each full execution window.

    Crazyflow stores post-tick states. The first new command takes effect
    after four ticks, so the first controller input is ticks[0, 3]. The
    next five inputs span the decision boundary. Drop the final command
    because the episode ends before all six of its ticks have executed.
    """
    batch = commands.shape[1]
    x = ticks.reshape(-1, batch, 17)[ph.DELAY - 1 : -(ph.TICKS - ph.DELAY + 1)].reshape(
        task.N - 1, ph.TICKS, batch, 17
    )
    w = 20 * (commands[:-1, None, :, :2] - ph.angles(x)) - 0.5 * x[..., 10:12]
    y = jnp.concatenate((w.mean(1), commands[:-1, :, 2:]), -1)
    return jnp.clip((y - net.OFFSET) / net.RATE_SCALE, -1, 1)


def samples(teacher: net.Params, key: jax.Array, batch: int) -> Samples:
    """Roll out the attitude teacher and return time-major pixel features, angles and labels."""
    k, d, h = jax.random.split(key, 3)
    scene = task.sample(
        k,
        batch,
        domain=jax.random.uniform(d, (batch, 1), minval=0.9, maxval=1.15),
        height=jax.random.uniform(h, (batch,), minval=0.052, maxval=0.057),
    )
    start = (
        scene.initial,
        jnp.broadcast_to(ph.NEUTRAL, (batch, 4)),
        net.empty_history(teacher, batch),
    )

    def step(carry: tuple, i: jax.Array) -> tuple:
        x, prev, mem = carry
        img = vision.render(
            x[:, :3], ph.rotation(x), scene.roll, scene.half, scene.sensor_keys[i], augment=True
        )
        features, rp = vision.features(img), ph.angles(x)
        u, mem = net.visual_step(teacher, features, rp, prev, mem)
        y, ticks = ph.step(x, prev, u, scene.disturbances[i])
        return (y, u, mem), (features, rp, u, ticks)

    features, rp, u, ticks = jax.lax.scan(step, start, jnp.arange(task.N))[1]
    return features[:-1], rp[:-1], rate_targets(u, ticks)


def student_loss(params: net.Params, data: Samples) -> jax.Array:
    """Fit normalized targets with the student's own actions in the recurrent loop."""
    batch = data[0].shape[1]

    def policy(carry: tuple, item: Samples) -> tuple:
        prev, memory = carry
        features, rp, target = item
        mu, memory = net._forward(params, net._inputs(features, rp, prev, rate=True), memory)
        u = net.OFFSET + net.RATE_SCALE * mu
        return (u, memory), jnp.mean((mu - target) ** 2 * jnp.array([1.0, 1.0, 0.35, 2.0]), -1)

    start = jnp.broadcast_to(ph.NEUTRAL, (batch, 4)), net.empty_history(params, batch)
    errors = jax.lax.scan(policy, start, data)[1]
    return (errors * jnp.where(jnp.arange(len(errors))[:, None] < 21, 1.0, 0.05)).mean()


def score(stats: np.ndarray) -> float:
    """Rank checkpoints by standard and reference success, mean margin and tracking cost."""
    return float(stats[0] + 0.2 * stats[2] + 0.0005 * stats[5] - 0.00005 * stats[7])


def convert(args: argparse.Namespace) -> None:
    """Train the rate actor and validate each saved checkpoint on the common scene bank."""
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    teacher = net.load_policy(args.init)
    tx = train.optimizer(LR, args.steps)

    def one(carry: State, key: jax.Array) -> tuple[State, jax.Array]:
        p, opt = carry
        data = samples(teacher, key, args.batch)
        value, grad = jax.value_and_grad(student_loss)(p, data)
        return train.update(tx, p, opt, grad), value

    student = initialize(teacher)
    carry = student, tx.init(student)
    validate = jax.jit(lambda p: train.validation(p, VALID_BATCH))

    @jax.jit
    def run(c: State, keys: jax.Array) -> tuple[State, jax.Array]:
        return jax.lax.scan(one, c, keys)

    config = {
        **vars(args),
        "method": "convert",
        "control": "rate",
        "obs": "rgb",
        "init_hash": hashlib.sha256(Path(args.init).read_bytes()).hexdigest(),
        "device": jax.devices()[0].device_kind,
        "jax": jax.__version__,
        "lr": LR,
        "val_batch": VALID_BATCH,
        "validation_seed": train.VALID_SEED,
        "update_names": ["loss"],
    }
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    start = time.monotonic()
    best = -1e6
    # The archived schedule folds in the *end* step before splitting a chunk.
    # Changing the validation interval also changes which teacher flights are sampled.
    for previous in range(0, args.steps, args.interval):
        i = min(previous + args.interval, args.steps)
        key = jax.random.fold_in(jax.random.key(args.seed), i)
        carry, values = run(carry, jax.random.split(key, i - previous))
        stats = np.array(validate(carry[0]))
        rank = score(stats)
        row = dict(zip(train.FIELDS, stats.tolist(), strict=True))
        row.update(
            step=i,
            seconds=round(time.monotonic() - start, 2),
            loss=float(values.mean()),
            score=rank,
        )
        row.update(samples=i * args.batch * (task.N - 1), update=[row["loss"]])
        print(json.dumps(row), flush=True)
        with (out / "curve.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        # Keep the historical JSON loss field while logging it once as train/loss.
        log_record(out, {k: v for k, v in row.items() if k != "loss"}, config)
        if rank > best:
            net.save(out / "best.npz", carry[0])
            best = rank
            (out / "best.json").write_text(json.dumps(row, indent=2) + "\n")
        net.save(out / "last.npz", carry[0])


def main() -> None:
    """Convert an RGB attitude teacher into a rate actor with online supervised updates."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--seed", type=int, default=302)
    parser.add_argument("--init", default="outputs/attitude.npz", help="RGB attitude teacher")
    parser.add_argument(
        "--interval", type=int, default=100, help="Validation and sampling interval"
    )
    args = parser.parse_args()
    if min(args.steps, args.batch, args.interval) <= 0:
        parser.error("steps, batch size and interval must be positive")
    convert(args)


if __name__ == "__main__":
    main()
