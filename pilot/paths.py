"""Batched planar references. All times in seconds and positions in metres."""

import jax
import jax.numpy as j


def hermite(t, h, v, a, w, b):
    """Zero positions at both knots, independently prescribed speeds and accelerations."""
    u = t / h
    c1 = h * v
    c2 = 0.5 * h * h * a
    z = h * w
    k = 0.5 * h * h * b
    c3 = -6 * c1 - 3 * c2 - 4 * z + k
    c4 = 8 * c1 + 3 * c2 + 7 * z - 2 * k
    c5 = -3 * c1 - c2 - 3 * z + k
    pos = u * (c1 + u * (c2 + u * (c3 + u * (c4 + u * c5))))
    vel = (c1 + u * (2 * c2 + u * (3 * c3 + u * (4 * c4 + u * 5 * c5)))) / h
    return pos, vel


def pieces(key, n, t, scale, zig_time, zig_max=1.5):
    # 24 knots cover the whole 10 s episode and its last preview even at 0.5 s.
    count = 24
    durations, ends, values = jax.random.split(key, 3)
    d = jax.random.uniform(durations, (n, 2, count))
    dt_poly = 1.5 + 2.5 * d
    dt_zig = zig_time + (zig_max - zig_time) * d

    def interval(dt):
        times = j.cumsum(dt, axis=-1)
        f = jax.vmap(jax.vmap(lambda k: j.searchsorted(k, t, side="left")))
        idx = f(times)
        h = j.take_along_axis(dt, idx, axis=2)
        offset = j.take_along_axis(times, idx, axis=2) - h
        return idx, h, j.clip(t - offset, 0, h)

    i, h, r = interval(dt_poly)
    knots = jax.random.uniform(ends, (n, 2, count + 1, 2), minval=-scale, maxval=scale)
    first = j.take_along_axis(knots, i[..., None], axis=2)
    last = j.take_along_axis(knots, (i + 1)[..., None], axis=2)
    poly = hermite(r, h, first[..., 0], first[..., 1], last[..., 0], last[..., 1])
    i, h, r = interval(dt_zig)
    z = jax.random.uniform(values, (n, 2, count)) - j.arange(count) % 2
    z = j.pad(z, ((0, 0), (0, 0), (1, 0)))
    a, b = (j.take_along_axis(z, k, axis=2) for k in (i, i + 1))
    v = (b - a) / h
    return poly, (a + r * v, v)


def star(t, radius, speed):
    segment = 2 * radius.reshape(-1, 1) * j.sin(2 * j.pi / 5) / speed
    s = j.maximum(t - 1, 0) / segment
    i = j.floor(s)

    def vertex(idx):
        angle = (idx * 2 % 5) * 2 * j.pi / 5
        return radius * j.stack((j.cos(angle), j.sin(angle)), 1)

    a, b = vertex(i), vertex(i + 1)
    lead = vertex(j.zeros_like(i))
    return j.where(t < 1, lead * t, a + (b - a) * (s - i)[:, None]), j.where(
        t < 1, lead, (b - a) / segment[:, None]
    )


def eight(t, period):
    k = 2 * j.pi / period
    a = k * t + j.pi / 2
    return (j.stack((j.cos(a), 0.5 * j.sin(2 * a)), 1), k * j.stack((-j.sin(a), j.cos(2 * a)), 1))


def circle(t):
    a = t * j.pi
    return (
        0.5 * j.stack((1 - j.cos(a), j.sin(a)), 1),
        0.5 * j.pi * j.stack((j.sin(a), j.cos(a)), 1),
    )


def references(xy):
    p, v = (a.swapaxes(1, 2) for a in xy)
    return j.concatenate([p, j.ones_like(p[:, :, :1]), v, j.zeros_like(p[:, :, :1])], -1)
