"""One shared Crazyflie racing-tracking MDP for all four JAX trainers."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import struct

from .rotations import (
    mat_to_6d,
    normalize_quat,
    quat_mul,
    quat_to_mat,
    rotation_angle_sq,
    rotvec_to_quat,
    safe_norm,
)


@struct.dataclass
class EnvState:
    x: jax.Array
    f: jax.Array
    prev_a: jax.Array
    age: jax.Array


@struct.dataclass
class Transition:
    """x1/f1 are terminal states before any reset; reset never enters WM targets."""

    x: jax.Array
    u: jax.Array
    x1: jax.Array
    f: jax.Array
    f1: jax.Array
    prev_a: jax.Array
    a: jax.Array
    reward: jax.Array
    terminated: jax.Array
    truncated: jax.Array


class RacingTask:
    def __init__(self, cfg, reference, physics):
        self.cfg, self.physics = cfg, physics
        self.ref = {
            k: jnp.asarray(v) for k, v in reference.items() if k in ("p", "q", "v", "w", "a", "u")
        }
        missing = {"p", "q", "v", "w", "u"} - self.ref.keys()
        if missing:
            raise ValueError(f"reference missing fields: {sorted(missing)}")
        self.n_frames = self.ref["p"].shape[0]
        if self.n_frames < 3:
            raise ValueError("reference needs at least three frames")
        self.scale = jnp.asarray(cfg.action_scale, dtype=jnp.float32)
        self.goal_offsets = jnp.array([1, 6, 11, 16, 21], dtype=jnp.int32)
        self.episode_steps = int(cfg.episode_steps)
        self.dt = float(cfg.dt)

    def features(self, x, f, prev_a):
        R = quat_to_mat(x[..., 3:7])
        Rt = jnp.swapaxes(R, -1, -2)
        body_v = jnp.einsum("...ij,...j->...i", Rt, x[..., 7:10])
        obs = jnp.concatenate((R[..., 2, :], body_v, x[..., 10:13], prev_a), -1)
        g = jnp.minimum(f[..., None] + self.goal_offsets, self.n_frames - 1)
        rel_p = jnp.einsum("...ij,...kj->...ki", Rt, self.ref["p"][g] - x[..., None, :3])
        rel_R = jnp.einsum("...ij,...kjl->...kil", Rt, quat_to_mat(self.ref["q"][g]))
        rel_v = jnp.einsum("...ij,...kj->...ki", Rt, self.ref["v"][g])
        goal = jnp.concatenate((rel_p, mat_to_6d(rel_R), rel_v), -1).reshape(x.shape[:-1] + (60,))
        rpm = x[..., 13:17] / self.physics.hover_rpm
        return jnp.concatenate((obs, goal, rpm), -1)

    def setpoint(self, a, f):
        u = self.ref["u"][f] + self.scale * a
        lo = jnp.array([0.0, -20.0, -20.0, -20.0], dtype=u.dtype)
        hi = jnp.array([self.physics.max_thrust, 20.0, 20.0, 20.0], dtype=u.dtype)
        return jnp.clip(u, lo, hi)

    def errors(self, x, f):
        return {
            "pos": safe_norm(x[..., :3] - self.ref["p"][f]),
            "rot": jnp.sqrt(jnp.maximum(rotation_angle_sq(x[..., 3:7], self.ref["q"][f]), 1e-16)),
            "vel": safe_norm(x[..., 7:10] - self.ref["v"][f]),
            "ang": safe_norm(x[..., 10:13] - self.ref["w"][f]),
        }

    def reward(self, x, f, a, prev_a):
        e = self.errors(x, f)
        reward = (
            2 * jnp.exp(-jnp.square(e["pos"] / 0.3))
            + jnp.exp(-jnp.square(e["rot"] / 0.5))
            + 0.5 * jnp.exp(-jnp.square(e["vel"] / 2))
            + 0.25 * jnp.exp(-jnp.square(e["ang"] / 4))
            - 0.05 * jnp.mean(jnp.square(a - prev_a), -1)
        )
        return reward * self.dt

    def soft_done(self, x, f):
        probability = jax.nn.sigmoid((self.errors(x, f)["pos"] - 1.0) / 0.1)
        return jnp.where(f >= self.n_frames - 1, 1.0, probability)

    def terminated(self, x, f):
        return (self.errors(x, f)["pos"] > 1.0) | ~jnp.all(jnp.isfinite(x), -1)

    def initial(self, key, n, random_phase=True, perturb=True):
        keys = jax.random.split(key, 5)
        f = (
            jax.random.randint(keys[0], (n,), 0, self.n_frames - 1)
            if random_phase
            else jnp.zeros(n, dtype=jnp.int32)
        )
        p, q, v, w = (self.ref[k][f] for k in ("p", "q", "v", "w"))
        if perturb:
            p = p + 0.1 * jax.random.normal(keys[1], (n, 3))
            q = normalize_quat(
                quat_mul(q, rotvec_to_quat(0.1 * jax.random.normal(keys[2], (n, 3))))
            )
            v = v + 0.3 * jax.random.normal(keys[3], (n, 3))
            w = w + 0.5 * jax.random.normal(keys[4], (n, 3))
        # A random reference-frame reset represents a drone already in flight:
        # motors start at the equal-RPM equilibrium for its FF collective thrust.
        # This is identical for every method, not a zero-RPM takeoff transient.
        rpm = self.physics.rpm_for_thrust(self.ref["u"][f, 0])
        x = jnp.concatenate((p, q, v, w, rpm), -1)
        return EnvState(x, f, jnp.zeros((n, 4), dtype=x.dtype), jnp.zeros(n, dtype=jnp.int32))

    def step(self, state, a, key):
        a = jnp.clip(a, -1.0, 1.0)
        u = self.setpoint(a, state.f)
        x1 = self.physics.step(state.x, u)
        f1 = jnp.minimum(state.f + 1, self.n_frames - 1)
        term = self.terminated(x1, f1)
        # Match the official nonfinite fallback while keeping a true failure flag.
        x1 = jnp.where(jnp.all(jnp.isfinite(x1), -1, keepdims=True), x1, state.x)
        reward = self.reward(x1, f1, a, state.prev_a)
        age = state.age + 1
        truncated = (age >= self.episode_steps) | (f1 >= self.n_frames - 1)
        transition = Transition(
            state.x, u, x1, state.f, f1, state.prev_a, a, reward, term, truncated
        )
        reset = self.initial(key, state.x.shape[0])
        done = term | truncated
        # Differentiable training rolls physics directly; real collection resets
        # must not create a gradient path into a different episode.
        reset = jax.tree.map(jax.lax.stop_gradient, reset)
        next_state = EnvState(
            jnp.where(done[..., None], reset.x, x1),
            jnp.where(done, reset.f, f1),
            jnp.where(done[..., None], reset.prev_a, a),
            jnp.where(done, reset.age, age),
        )
        return next_state, transition
