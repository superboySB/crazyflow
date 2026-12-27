"""Causal force estimate from the linear momentum of the UAM subtree and previous command."""

import os

import numpy as np


def advance(xp, w, est, trend, reading):
    residual = reading - est
    obs = xp.stack(
        [
            xp.log1p(xp.abs(residual) * 10),
            xp.log1p(xp.abs(trend) * 30),
            xp.tanh(residual * trend * 400),
            xp.abs(est) * 0.12,
            xp.tanh(residual * est),
        ],
        axis=-1,
    )
    hidden = xp.tanh(obs @ w[0] + w[1])
    hidden = xp.tanh(hidden @ w[2] + w[3])
    gates = 1.0 / (1.0 + xp.exp(-xp.clip(hidden @ w[4] + w[5], -12.0, 12.0)))
    limited = xp.clip(residual, -1.0, 1.0)
    velocity = xp.clip(gates[..., 1] * trend + gates[..., 2] * limited, -0.4, 0.4)
    return xp.clip(est + gates[..., 0] * limited + velocity, -10.0, 10.0), velocity


def load(path):
    with np.load(path, allow_pickle=False) as src:
        return tuple(src[f"p{i}"] for i in range(6))


class Observer:
    def __init__(self, weights):
        self.weights = weights
        self.previous = None
        self.est = np.zeros(3)
        self.trend = np.zeros(3)

    def predict(self, time, momentum):
        if self.previous is None or time <= self.previous[0]:
            self.est = np.zeros(3)
            self.trend = np.zeros(3)
        else:
            t, p, u = self.previous
            reading = (momentum - p) / (time - t) - u
            if self.weights is None:
                self.est += 0.35 * np.clip(reading - self.est, -1.0, 1.0)
            else:
                self.est, self.trend = advance(np, self.weights, self.est, self.trend, reading)
        return self.est.copy()


def install(path):
    import mujoco
    from ee_sim_env import UAMBaseTask

    weights = None if path == "fixed" else load(path)
    scale = float(os.getenv("CF_SCALE", "1.0"))
    if not 0.0 <= scale <= 1.25:
        raise ValueError("Expected CF_SCALE in [0,1.25]")
    before_step = UAMBaseTask.before_step

    def compensate(self, action, physics, trajectory=None):
        model, data = physics.model.ptr, physics.data.ptr
        if not hasattr(self, "cf_observer"):
            self.cf_observer = Observer(weights)
            self.cf_body = model.body("base_link").id
        # Only uses subtree kinematics for the flying robot, including its arm.
        mujoco.mj_subtreeVel(model, data)
        momentum = (model.body_subtreemass[self.cf_body] * data.subtree_linvel[self.cf_body]).copy()
        tick = float(data.time)
        estimate = scale * self.cf_observer.predict(tick, momentum)
        result = before_step(self, action, physics, trajectory)
        # u_prev is filled by the upstream MPC before gusts. The correction is additive.
        self.cf_observer.previous = (tick, momentum, self.u_prev[:3].copy() - estimate)
        data.ctrl[:3] -= estimate
        return result

    UAMBaseTask.before_step = compensate
