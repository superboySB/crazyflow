"""Device replay of genuine, pre-reset physical transitions."""

import jax
import jax.numpy as jnp
from flax import struct


@struct.dataclass
class Replay:
    """A ring along time; worlds never mix inside a supervised sequence."""

    x: jax.Array
    u: jax.Array
    x1: jax.Array
    f: jax.Array
    prev_a: jax.Array
    done: jax.Array
    cursor: jax.Array
    size: jax.Array


def create_replay(capacity: int, worlds: int) -> Replay:
    return Replay(
        jnp.zeros((capacity, worlds, 17)),
        jnp.zeros((capacity, worlds, 4)),
        jnp.zeros((capacity, worlds, 17)),
        jnp.zeros((capacity, worlds), jnp.int32),
        jnp.zeros((capacity, worlds, 4)),
        jnp.zeros((capacity, worlds), jnp.bool_),
        jnp.array(0, jnp.int32),
        jnp.array(0, jnp.int32),
    )


def add_transition(replay: Replay, tr) -> Replay:
    i = replay.cursor
    capacity = replay.x.shape[0]
    return replay.replace(
        x=replay.x.at[i].set(tr.x),
        u=replay.u.at[i].set(tr.u),
        x1=replay.x1.at[i].set(tr.x1),
        f=replay.f.at[i].set(tr.f),
        prev_a=replay.prev_a.at[i].set(tr.prev_a),
        done=replay.done.at[i].set(tr.terminated | tr.truncated),
        cursor=(i + 1) % capacity,
        size=jnp.minimum(replay.size + 1, capacity),
    )


def sample_starts(replay: Replay, key: jax.Array, count: int) -> dict:
    kt, kw = jax.random.split(key)
    logical = jax.random.randint(kt, (count,), 0, replay.size)
    time = (replay.cursor - replay.size + logical) % replay.x.shape[0]
    world = jax.random.randint(kw, (count,), 0, replay.x.shape[1])
    return {
        "x": replay.x[time, world],
        "f": replay.f[time, world],
        "prev_a": replay.prev_a[time, world],
    }


def sample_windows(replay: Replay, key: jax.Array, count: int, length: int) -> dict:
    kt, kw = jax.random.split(key)
    logical = jax.random.randint(kt, (count,), 0, replay.size - length + 1)
    times = (replay.cursor - replay.size + logical[:, None] + jnp.arange(length)) % replay.x.shape[
        0
    ]
    worlds = jax.random.randint(kw, (count,), 0, replay.x.shape[1])[:, None]
    done = replay.done[times, worlds]
    # The terminal transition itself is valid. Only its successors cross a reset.
    mask = jnp.cumprod(jnp.concatenate((jnp.ones_like(done[:, :1]), ~done[:, :-1]), 1), axis=1)
    return {
        "x": replay.x[times[:, 0], worlds[:, 0]],
        "u": replay.u[times, worlds],
        "x1": replay.x1[times, worlds],
        "mask": mask.astype(jnp.float32),
    }
