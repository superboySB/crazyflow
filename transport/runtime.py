"""Construct the official environment, actors, trainers and rollout functions."""

import hashlib
import os
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from dgppo.algo import make_algo
from dgppo.env import make_env
from dgppo.trainer.utils import test_rollout

# The official LiDAR module sets the deprecated jax_platform_name to CPU at
# import. Respect our explicit Docker selection without modifying that source.
PLATFORM = os.environ.get("JAX_PLATFORMS", "cpu")
if PLATFORM == "cuda":
    os.environ["JAX_PLATFORM_NAME"] = "gpu"
    jax.config.update("jax_platform_name", "gpu")

MODEL = "VMASCollaborativeTransportLidar_dgppo_seed0"
ORIGINAL = Path("upstream/pretrained") / MODEL
VAL = 20261227
TEST = 132974
SPECS = {
    "demo": dict(max_stiffness=0.15, agent_vertex_constraint=0.30),
    "train": {},
    "three": dict(min_num_agents=3, max_num_agents=3),
    "four": dict(min_num_agents=4, max_num_agents=4),
    "five": dict(min_num_agents=5, max_num_agents=5),
    "six": dict(num_agents=6, min_num_agents=6, max_num_agents=6),
    "stiff": dict(min_stiffness=0.30, max_stiffness=0.45),
    "dense": dict(num_obs=8),
}


def verify():
    for line in Path("upstream.sha256").read_text().splitlines():
        digest, path = line.split("  ", 1)
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed upstream file: {path}")
    if PLATFORM == "cuda" and jax.default_backend() != "gpu":
        raise RuntimeError(f"Requested CUDA, got {jax.devices()}")
    print("backend", jax.devices(), "JAX", jax.__version__, flush=True)


def environment(suite="train", reward=None):
    kwargs = dict(
        num_agents=5,
        num_obs=5,
        n_rays=32,
        min_num_agents=3,
        max_num_agents=5,
        min_stiffness=0.05,
        max_stiffness=0.30,
        agent_vertex_constraint=0.20,
    )
    kwargs.update(SPECS[suite])
    if reward:
        if any(not k.startswith("reward_") for k in reward):
            raise ValueError("Only reward coefficients can be adjusted")
        kwargs.update(reward)
    return make_env("VMASCollaborativeTransportLidar", **kwargs)


def controller(env, seed=0, cfg=None):
    cfg = cfg or {}
    algo = make_algo(
        algo="dgppo",
        env=env,
        node_dim=env.node_dim,
        edge_dim=env.edge_dim,
        state_dim=env.state_dim,
        action_dim=env.action_dim,
        n_agents=env.num_agents,
        actor_gnn_layers=2,
        Vl_gnn_layers=2,
        Vh_gnn_layers=1,
        use_rnn=True,
        rnn_layers=1,
        rnn_step=16,
        use_lstm=False,
        batch_size=cfg.get("minibatch", 16384),
        train_steps=cfg.get("updates", 200000),
        lr_actor=cfg.get("actor_lr", 0.0003),
        lr_Vl=cfg.get("critic_lr", 0.001),
        lr_Vh=cfg.get("critic_lr", 0.001),
        cbf_weight=cfg.get("cbf_weight", 1.0),
        cbf_schedule=cfg.get("schedule", True),
        coef_ent=cfg.get("entropy", 0.01),
        clip_eps=cfg.get("clip", 0.25),
        seed=seed,
    )
    if cfg.get("initialize", "published") == "published":
        algo.load(str(ORIGINAL / "models"), 200000)
    return algo


def keys(seed, count):
    """Same split chain as test.py, including the 1000-way episode split."""
    if not 1 <= count <= 1000:
        raise ValueError("Use 1..1000 episodes per test key")
    root = jax.random.split(jax.random.PRNGKey(seed), 1000)[:count]
    return jax.vmap(lambda k: jax.random.split(k)[0])(root)


def measurements(path):
    s = path.graph.env_states
    xy = s.object[:, 0, :2] - s.goal[:, 0, :2]
    angle = s.object[:, 0, 4] - s.goal[:, 0, 2]
    d = jnp.linalg.norm(xy, axis=-1)
    yaw = jnp.abs(jnp.arctan2(jnp.sin(angle), jnp.cos(angle)))
    speed = jnp.linalg.norm(s.object[:, 0, 2:4], axis=-1)
    bad = path.costs >= 0
    safe = ~bad.any()
    hit = d.min() <= 0.10
    pose = (d <= 0.10) & (yaw <= jnp.deg2rad(15.0))
    still = pose & (speed <= 0.10) & (jnp.abs(s.object[:, 0, 5]) <= 0.35)
    return dict(
        reward=path.rewards.sum(),
        cost=path.costs.max(),
        team_safe=safe,
        safe_rate=1.0 - bad.any(axis=(0, 2)).mean(),
        success=hit,
        delivered=safe & hit,
        reach20=d.min() <= 0.2,
        reach30=d.min() <= 0.3,
        reach50=d.min() <= 0.5,
        pose=safe & pose[-1],
        settled=safe & still[-10:].all(),
        distance=d[-1],
        minimum=d.min(),
        angle=yaw[-1],
        speed=speed[-1],
        agents=s.real_num_agents[0],
        stiffness=s.stiffness[0],
        pair=bad[..., 0].any(),
        obstacle=bad[..., 1].any(),
        payload=bad[..., 2].any(),
        extension=bad[..., 3].any(),
    )


def eval_fn(env, algo):
    def single(actor, key):
        rollout = test_rollout(
            env, partial(algo.act, params={"policy": actor}), algo.init_rnn_state, key
        )
        return measurements(rollout)

    return jax.jit(jax.vmap(single, in_axes=(None, 0)))


def summarize(samples):
    avg = {name: float(v.mean(dtype=np.float64)) for name, v in samples.items()}
    avg["score"] = (
        1.6 * avg["delivered"]
        + 0.75 * avg["settled"]
        + 0.4 * avg["team_safe"]
        - 0.2 * avg["distance"]
        - 0.10 * avg["angle"]
    )
    if not np.isfinite(list(avg.values())).all():
        raise FloatingPointError(avg)
    return avg
