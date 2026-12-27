"""Optional deployment-only acceleration feedback on visible graph edges."""

import json
from itertools import product

import jax
import jax.numpy as jnp
import numpy as np

from . import runtime as rt

VAL = 148207
TEST = 993208
GRID = [(0.0, 0.0, 0.0)] + list(product((0.12, 0.20), (18.0, 42.0, 76.0), (0.0, 22.0)))


def normal(offset):
    distance = jnp.sqrt(jnp.sum(offset**2, axis=-1) + 1e-12)
    return offset / distance[..., None], distance


def corrected(action, nodes, edges, receivers, senders, gains):
    """Use only incoming graph edges, including original LiDAR gating.

    The official graph pads invalid pairs by replacing both endpoint IDs,
    keeping their feature values. Always mask them before forming any force.
    """
    horizon, pair_gain, obs_gain = gains
    n = action.shape[0]
    pair_count = n * n
    ids = jnp.arange(n)
    valid = (
        (receivers[:pair_count].reshape(n, n) == ids[:, None])
        & (senders[:pair_count].reshape(n, n) == ids[None, :])
        & (ids[:, None] != ids[None, :])
    )
    pair = edges[:pair_count].reshape(n, n, -1)
    u, d = normal(pair[..., :2])
    radial = (u * pair[..., 2:4]).sum(-1)
    need = jnp.maximum(0.184 - d - horizon * jnp.minimum(radial, 0.0), 0.0)
    push = 0.5 * pair_gain * jnp.where(valid, need, 0.0)
    feedback = (push[..., None] * u).sum(1)
    # The closest visible return per drone, with that drone's noisy velocity.
    rays = edges[pair_count:, :2].reshape(n, -1, 2)
    lidar = receivers[pair_count:].reshape(n, -1) == ids[:, None]
    normal_r, distance = normal(rays)
    nearest = jnp.argmin(jnp.where(lidar, distance, jnp.inf), axis=-1)
    direct = normal_r[ids, nearest]
    toward = (direct * nodes[:n, 2:4]).sum(-1)
    gap = distance[ids, nearest] + horizon * jnp.minimum(toward, 0.0)
    strength = obs_gain * jnp.where(lidar.any(-1), jnp.maximum(0.096 - gap, 0.0), 0.0)
    feedback += strength[:, None] * direct
    _, amplitude = normal(feedback)
    feedback *= jnp.minimum(1.0, 0.25 / amplitude)[:, None]
    return jnp.clip(action + feedback, -1.0, 1.0)


def policy(algo, actor, gains):
    def apply(graph, state):
        action, updated = algo.act(graph, state, params={"policy": actor})
        if gains is not None:
            action = corrected(
                action, graph.nodes, graph.edges, graph.receivers, graph.senders, gains
            )
        return action, updated

    return apply


def tune(args):
    """Tune only on the original actor and a fresh validation key."""
    env = rt.environment()
    algo = rt.controller(env)
    actor = algo.params["policy"]
    random = rt.keys(VAL, 256)

    def single(key, gains, actor):
        roll = rt.test_rollout(
            env, policy(algo, actor, gains), algo.init_rnn_state, key
        )
        return rt.measurements(roll)

    batched = jax.jit(jax.vmap(single, in_axes=(0, None, None)))
    rows = []
    for gains in GRID:
        data = jax.device_get(batched(random, np.array(gains, dtype=np.float32), actor))
        row = rt.summarize(data)
        rows.append(dict(gains=gains, **row))
        print(
            gains,
            {
                s: round(row[s], 5)
                for s in ("delivered", "settled", "team_safe", "score")
            },
            flush=True,
        )
    best = max(rows, key=lambda row: row["score"])
    args.output.mkdir(exist_ok=True, parents=True)
    result = dict(seed=VAL, count=256, gains=best["gains"], rows=rows)
    (args.output / "guard.json").write_text(json.dumps(result, indent=2) + "\n")
