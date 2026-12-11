"""JAX ports of the official tracking world models, extended by motor RPM.

The shared Crazyflie state is ``[p_world, q_xyzw, v_world, w_body, rpm]``.
SuperTrack predicts mean accelerations and an RPM increment; SuperMimic predicts
position, orientation, velocity, angular velocity and RPM increments. Neither
model reads the reference, absolute position or heading. Both are fitted with
the same recurrent, normalized next-state loss under recorded CTBR commands.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import optax
from flax import struct

from .networks import MLP, Norm, denormalize, norm_init, norm_update, normalize
from .rotations import (
    normalize_quat,
    quat_conj,
    quat_mul,
    quat_to_mat,
    quat_to_rotvec,
    rotvec_to_quat,
)


@struct.dataclass
class ModelState:
    """Parameters, optimizer and three immutable running moment estimators."""

    params: Any
    opt_state: Any
    in_norm: Norm
    out_norm: Norm
    err_norm: Norm


def _rotate(matrix, vector):
    return jnp.einsum("...ij,...j->...i", matrix, vector)


class LearnedDynamics:
    """A learned physical transition; policy gradients retain input derivatives."""

    def __init__(self, cfg, physics, kind: str):
        if kind not in ("acceleration", "increment"):
            raise ValueError(f"Unknown world-model parameterization: {kind!r}")
        self.kind = kind
        self.dt = float(cfg.dt)
        self.substeps = int(cfg.substeps)
        # The physical integrator may expose its matching closed-form
        # coefficient. The default is NDM's semi-implicit Euler coefficient.
        self.pos_coef = float(
            getattr(
                physics,
                "wm_position_coefficient",
                (self.substeps + 1) / (2 * self.substeps) * self.dt,
            )
        )
        self.output_dim = 10 if kind == "acceleration" else 16
        self.net = MLP(
            tuple(cfg.wm_hidden),
            self.output_dim,
            activation="silu",
            layer_norm=True,
            zero_output=True,
        )
        self.optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(cfg.wm_lr))
        self.error_floor = jnp.array(
            [5e-4] * 3 + [1e-3] * 3 + [1e-2] * 3 + [5e-2] * 3 + [1.0] * 4, dtype=jnp.float32
        )

    def init(self, key) -> ModelState:
        """Start from scratch, with a zero final layer as in the official WM."""
        params = self.net.init(key, jnp.zeros((1, 17), jnp.float32))
        out_floor = jnp.full(self.output_dim, 1e-4)
        if self.kind == "acceleration":
            out_floor = out_floor.at[:6].set(1e-4 / self.dt)
        return ModelState(
            params=params,
            opt_state=self.optimizer.init(params),
            in_norm=norm_init(17),
            out_norm=norm_init(self.output_dim, out_floor),
            err_norm=norm_init(16, self.error_floor),
        )

    @staticmethod
    def features(x, u):
        """17 inputs: body up, body velocity, body rates, four RPM, CTBR."""
        rotation = quat_to_mat(x[..., 3:7])
        transpose = jnp.swapaxes(rotation, -1, -2)
        return jnp.concatenate(
            (
                rotation[..., 2, :],
                _rotate(transpose, x[..., 7:10]),
                x[..., 10:13],
                x[..., 13:17],
                u,
            ),
            axis=-1,
        )

    @staticmethod
    def increments(x, x1):
        """16 true increments in the initial state's body frame."""
        transpose = jnp.swapaxes(quat_to_mat(x[..., 3:7]), -1, -2)
        relative_q = quat_mul(quat_conj(normalize_quat(x[..., 3:7])), x1[..., 3:7])
        return jnp.concatenate(
            (
                _rotate(transpose, x1[..., :3] - x[..., :3]),
                quat_to_rotvec(relative_q),
                _rotate(transpose, x1[..., 7:10] - x[..., 7:10]),
                x1[..., 10:13] - x[..., 10:13],
                x1[..., 13:17] - x[..., 13:17],
            ),
            axis=-1,
        )

    def targets(self, x, x1):
        """Regression units: six accelerations + four RPM increments, or 16 increments."""
        increments = self.increments(x, x1)
        if self.kind == "increment":
            return increments
        return jnp.concatenate((increments[..., 6:12] / self.dt, increments[..., 12:16]), -1)

    @staticmethod
    def errors(x_pred, x_true):
        """Raw 16-D next-state error, represented in the TRUE state's frame.

        Error normalization divides by increment spread without subtracting its
        mean. This is different from normalizing a regression target.
        """
        return LearnedDynamics.increments(x_true, x_pred)

    def decode(self, x, outputs):
        """Convert physical-unit network outputs into a 17-D manifold state."""
        rotation = quat_to_mat(x[..., 3:7])
        p, q, v, w, rpm = (x[..., :3], x[..., 3:7], x[..., 7:10], x[..., 10:13], x[..., 13:17])
        if self.kind == "acceleration":
            acceleration = _rotate(rotation, outputs[..., :3])
            angular_acceleration = outputs[..., 3:6]
            p1 = p + self.dt * (v + self.pos_coef * acceleration)
            theta = self.dt * (w + self.pos_coef * angular_acceleration)
            v1 = v + self.dt * acceleration
            w1 = w + self.dt * angular_acceleration
            rpm1 = rpm + outputs[..., 6:10]
        else:
            p1 = p + _rotate(rotation, outputs[..., :3])
            theta = outputs[..., 3:6]
            v1 = v + _rotate(rotation, outputs[..., 6:9])
            w1 = w + outputs[..., 9:12]
            rpm1 = rpm + outputs[..., 12:16]
        q1 = normalize_quat(quat_mul(q, rotvec_to_quat(theta)))
        return jnp.concatenate((p1, q1, v1, w1, rpm1), axis=-1)

    def predict(self, state: ModelState, x, u):
        """Differentiable transition with frozen normalizer statistics."""
        output = self.net.apply(state.params, normalize(state.in_norm, self.features(x, u)))
        return self.decode(x, denormalize(state.out_norm, output))

    def update_stats(self, state: ModelState, x, u, x1) -> ModelState:
        """Fit moments on actual physical transitions, never imagined states."""
        return state.replace(
            in_norm=norm_update(state.in_norm, jax.lax.stop_gradient(self.features(x, u))),
            out_norm=norm_update(state.out_norm, jax.lax.stop_gradient(self.targets(x, x1))),
            err_norm=norm_update(state.err_norm, jax.lax.stop_gradient(self.increments(x, x1))),
        )

    def rollout_loss(self, state: ModelState, batch):
        """Recurrent WM loss, with no teacher-forcing inside a replay window.

        ``mask[:, j]`` includes the transition ending an episode; only later
        transitions are excluded. Enforce prefix validity so a reset cannot
        resume the old rollout. The sum over valid steps divided by windows
        matches the official objective, rather than giving short windows more
        weight by dividing by their number of valid steps.
        """
        x0 = batch["x"]
        commands, targets = batch["u"], batch["x1"]
        mask = jnp.cumprod(jnp.asarray(batch["mask"], jnp.float32), axis=1)
        std = jnp.maximum(
            jnp.sqrt(jnp.maximum(state.err_norm.var, 0.0)),
            jnp.maximum(state.err_norm.min_std, self.error_floor),
        )

        def step(x, item):
            command, target, valid = item
            valid = valid > 0
            # Invalid tails may contain another episode, stale NaNs or a very
            # long imaginary divergence. Keep them outside both the loss and
            # the recurrent graph, rather than multiplying NaN errors by zero.
            safe_x = jnp.where(valid[..., None], x, jax.lax.stop_gradient(x0))
            command = jnp.where(valid[..., None], command, 0.0)
            prediction = self.predict(state, safe_x, command)
            target = jnp.where(valid[..., None], target, jax.lax.stop_gradient(prediction))
            error = self.errors(prediction, target) / std
            squared_error = jnp.mean(jnp.square(error), axis=-1)
            loss = jnp.where(valid, squared_error, 0.0)
            carry = jnp.where(valid[..., None], prediction, jax.lax.stop_gradient(x0))
            return carry, loss

        items = (jnp.swapaxes(commands, 0, 1), jnp.swapaxes(targets, 0, 1), mask.T)
        _, losses = jax.lax.scan(step, x0, items)
        return losses.sum() / x0.shape[0]

    def fit(self, state: ModelState, batch):
        """One clipped Adam update; callers can JIT this bound method."""

        def loss_function(params):
            return self.rollout_loss(state.replace(params=params), batch)

        loss, gradients = jax.value_and_grad(loss_function)(state.params)
        grad_norm = optax.global_norm(gradients)
        updates, optimizer_state = self.optimizer.update(gradients, state.opt_state, state.params)
        params = optax.apply_updates(state.params, updates)
        return state.replace(params=params, opt_state=optimizer_state), {
            "wm_loss": loss,
            "wm_grad_norm": grad_norm,
        }
