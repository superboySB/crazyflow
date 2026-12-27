"""A decentralized starting policy using only the official per-aircraft observation."""

import jax.numpy as jnp

# Lateral gains, altitude gains, attitude and rate gains, yaw, action memory, lift.
DEFAULT = (4.0, 3.0, 7.0, 2.0, 9.0, 5.0, 280.0, 25.0, 8.0, 0.38, 0.25, 0.49)


def geometric(x, gains=None, j=jnp):
    g = DEFAULT if gains is None else gains
    kp, kd, kr, kvr, kz, kvz, krot, kgyro, kyaw, remember, integrate, bias = g
    e = x[..., 0:3]
    vp = x[..., 3:6]
    r = x[..., 6:9]
    v = x[..., 18:21]
    omega = x[..., 21:24]
    prev = x[..., 24:28]
    n = (x.shape[-1] - 28) // 3 + 1

    def norm(a):
        return j.sqrt(j.sum(a * a, axis=-1, keepdims=True) + 1e-5)

    if n > 1:
        others = j.stack([x[..., 28 + 3 * i : 31 + 3 * i] for i in range(n - 1)], axis=-2)
        dr = r[..., :2] - j.mean(others[..., :2], axis=-2)
        direction = dr / norm(dr)
        d = 0.148 * direction
        push = j.clip((0.28 - norm(dr)) * 16, 0.0, 2.0) * direction
        tension = direction * 0.57
    else:
        d = tension = push = 0.0
    lateral = (
        kp * e[..., :2]
        - kd * v[..., :2]
        + kr * (d - r[..., :2])
        - kvr * (v[..., :2] - vp[..., :2])
        + push
        + tension
    )
    lateral = lateral * j.minimum(1.0, 4.8 / norm(lateral))
    prev_mean = j.mean(prev, axis=-1, keepdims=True)
    t = j.where(prev_mean < -0.99, bias, prev_mean)
    collective = bias + 0.153 * (kz * e[..., 2:3] - kvz * v[..., 2:3]) + integrate * (t - bias)
    collective = j.clip(collective, -0.36, 0.79)
    xw, yw = lateral[..., 0:1] / 9.81, lateral[..., 1:2] / 9.81
    ex = -x[..., 10:11] * xw - x[..., 13:14] * yw - x[..., 16:17]
    ey = x[..., 9:10] * xw + x[..., 12:13] * yw + x[..., 15:16]
    roll = 0.00201 * (krot * ex - kgyro * omega[..., 0:1])
    pitch = 0.00201 * (krot * ey - kgyro * omega[..., 1:2])
    yaw = -0.0193 * kyaw * omega[..., 2:3]
    rx = j.array([-1.0, -1.0, 1.0, 1.0])
    ry = j.array([-1.0, 1.0, 1.0, -1.0])
    rz = j.array([-1.0, 1.0, -1.0, 1.0])
    delta = roll * rx + pitch * ry + yaw * rz + remember * (prev - prev_mean)
    return j.clip(collective + delta, -1.0, 1.0)
