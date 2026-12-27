"""Vectorize official MultiQuadEnv.reset and .step, preserving 250 Hz MJX dynamics."""

from typing import NamedTuple

import jax
import jax.numpy as j
import numpy as np
import yaml

from .source import SRC, start


def training(n, free=False):
    name = {1: "single_quad", 2: "two_quad", 3: "three_quad"}[n]
    if free:
        if n != 1:
            raise ValueError("The official no-payload task supports only one aircraft.")
        name = "single_quad_no_payload"
    defaults = yaml.safe_load((SRC / "crazymarl/configs/defaults/training.yaml").read_text())
    override = yaml.safe_load((SRC / f"crazymarl/train/configs/{name}.yaml").read_text())
    out = defaults["training"]["ENV_KWARGS"]
    coeff = out["reward_coeffs"]
    out.update(override["training"]["ENV_KWARGS"])
    out["reward_coeffs"] = {**coeff, **out["reward_coeffs"]}
    return out


def figure(length):
    t = np.linspace(0, 2 * np.pi, length)
    return np.column_stack((np.sin(t), np.sin(2 * t), np.full_like(t, 1.5))).tolist()


class State(NamedTuple):
    qpos: jax.Array
    qvel: jax.Array
    warm: jax.Array
    xpos: jax.Array
    xquat: jax.Array
    cvel: jax.Array
    obs: jax.Array
    metrics: dict


def pack(s):
    ps = s.pipeline_state
    return State(ps.qpos, ps.qvel, ps.qacc_warmstart, ps.xpos, ps.xquat, ps.cvel, s.obs, s.metrics)


class World:
    def __init__(self, n=2, flight=False, free=False, **settings):
        start()
        from crazymarl.envs.multi_quad_env import MultiQuadEnv
        from crazymarl.observations.multi_quad_observation import get_ix4_mappings

        cfg = {"num_quads": n} if flight else training(n, free)
        cfg.update(settings)
        self.n = n
        self.cfg = cfg
        self.env = MultiQuadEnv(**cfg)
        self.ids = self.env.ids
        self.index = j.stack(list(get_ix4_mappings(n)[1].values()))
        blank = jax.eval_shape(self.env.reset, jax.random.PRNGKey(0))
        self.empty = jax.tree.map(lambda x: j.zeros(x.shape, x.dtype), blank)

    def observe(self, state):
        return state.obs[..., self.index]

    def reset(self, key):
        return pack(self.env.reset(key))

    def batch(self, key, n):
        return jax.vmap(self.reset)(jax.random.split(key, n))

    def unpack(self, s):
        ps = self.empty.pipeline_state.replace(
            qpos=s.qpos,
            qvel=s.qvel,
            qacc_warmstart=s.warm,
            xpos=s.xpos,
            xquat=s.xquat,
            cvel=s.cvel,
            time=s.metrics["time"],
        )
        return self.empty.replace(pipeline_state=ps, obs=s.obs, metrics=s.metrics)

    def step(self, s, u):
        nxt = self.env.step(self.unpack(s), u.reshape(-1))
        return pack(nxt), nxt.reward, nxt.done > 0

    def advance(self, state, u):
        return jax.vmap(self.step)(state, u)


def switch(mask, yes, no):
    return jax.tree.map(
        lambda x, y: j.where(mask.reshape((mask.shape[0],) + (1,) * (x.ndim - 1)), x, y), yes, no
    )
