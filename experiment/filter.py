"""Flight-time implementation. Only measured velocity and accepted images enter the filter."""

import numpy as np


def features(xp, delta, height, dt, count, scale):
    s = 0.004 + 0.012 * xp.maximum(0.0, height) ** 2
    z = xp.ones_like(delta)
    return xp.stack(
        (
            xp.log1p(xp.abs(delta) / s),
            xp.log(s / 0.01) * z,
            xp.minimum(dt, 2.0) * z,
            xp.log1p(count) * z * 0.4,
            scale * z / 0.01,
        ),
        axis=-1,
    )


def update(xp, w, estimate, scale, measurement, height, dt, count):
    delta = measurement - estimate
    obs = features(xp, delta, height, dt, count, scale)
    hidden = xp.tanh(obs @ w[0] + w[1])
    hidden = xp.tanh(hidden @ w[2] + w[3])
    gain = 1.0 / (1.0 + xp.exp(-xp.clip((hidden @ w[4] + w[5])[..., 0], -10.0, 10.0)))
    residual = xp.minimum(0.1, xp.abs(delta))
    return estimate + gain * delta, 0.85 * scale + 0.15 * residual


def load(path):
    with np.load(path, allow_pickle=False) as src:
        return tuple(src[f"p{i}"] for i in range(6))


def observer(mission, weights=None, constant=None, bandwidth=1.0):
    """Extend the upstream mission's accepted-fix path. Preserve the capture gate and retry."""

    if not 1 <= bandwidth <= 2.5:
        raise ValueError("Expected a descent multiplier in [1, 2.5]")

    class Descent(mission):
        def _descend(self, ph_hat, yaw_sp):
            if self.strategy != "proposed" or bandwidth == 1:
                return super()._descend(ph_hat, yaw_sp)
            ctrl = self.v.ctrl
            kp, kv = ctrl.kp.copy(), ctrl.kv.copy()
            try:
                ctrl.kp[:2] *= bandwidth
                ctrl.kv[:2] *= bandwidth
                return super()._descend(ph_hat, yaw_sp)
            finally:
                ctrl.kp[:] = kp
                ctrl.kv[:] = kv

    if weights is None and constant is None:
        return Descent

    class Fusion(Descent):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.odometry = np.zeros(3)
            self.last_v = self.v.v_est.copy()
            self.last_time = self.v.t
            self.origin = None
            self.scale = np.full(3, 0.02)
            self.seen = 0
            self.captures = {}
            camera = self.vision_fn

            def record(t):
                reading = camera(t)
                if reading is not None:
                    self.captures[t] = self.odometry.copy()
                return reading

            self.vision_fn = record

        def _vision_update(self):
            if self.strategy != "proposed":
                return super()._vision_update()
            t = self.v.t
            self.odometry += 0.5 * (t - self.last_time) * (self.v.v_est + self.last_v)
            self.last_time = t
            self.last_v = self.v.v_est.copy()
            previous = self.fix_count
            available = [entry for entry in self.pending if entry[0] <= t]
            super()._vision_update()
            for _, tc, m in available:
                sample = self.captures.pop(tc)
                if previous == self.fix_count:
                    continue
                z = m["p"] - sample
                if self.origin is None:
                    self.origin = z
                elif constant is not None:
                    self.origin += constant * (z - self.origin)
                else:
                    height = max(float(m["p"][2] - self.dock[2]), 0.0)
                    self.origin, self.scale = update(
                        np,
                        weights,
                        self.origin,
                        self.scale,
                        z,
                        height,
                        tc - self.last_camera,
                        self.seen,
                    )
                self.last_camera = tc
                self.seen += 1

        def p_hat(self):
            if self.origin is None:
                return super().p_hat()
            return self.origin + self.odometry

    return Fusion
