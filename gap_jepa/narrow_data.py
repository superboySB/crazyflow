"""A second blind set of thinner slits, with oblique curved side extensions."""

import numpy as np

from flight.sealed import verify

N = 2048
SEED = 553719
SIMULATION = 6403
NAMES = ("double arch", "bent fin", "cutout", "hook")
# The arms connect to the two long edges. A third short edge has a
# continuously swept arc that is absent from the training profiles.
PROFILES = np.array(
    [
        [
            [0.16, 0],
            [0.06, 0.48],
            [0.11, 0.92],
            [0.28, 1.05],
            [0.50, 0.42],
            [0.71, 1.08],
            [0.87, 0.88],
            [0.91, 0.46],
            [0.83, 0],
        ],
        [
            [0.22, 0],
            [0.44, 0.66],
            [0.83, 1.06],
            [0.93, 0.92],
            [0.86, 0.64],
            [0.64, 0.49],
            [0.58, 0.19],
            [0.72, 0.14],
            [0.68, 0],
        ],
        [
            [0.20, 0],
            [0.05, 0.68],
            [0.12, 1.01],
            [0.35, 0.78],
            [0.29, 0.34],
            [0.67, 0.36],
            [0.73, 1.11],
            [0.93, 0.87],
            [0.76, 0],
        ],
        [
            [0.18, 0],
            [0.10, 0.76],
            [0.33, 1.01],
            [0.85, 1.04],
            [0.91, 0.73],
            [0.35, 0.59],
            [0.41, 0.32],
            [0.66, 0.26],
            [0.59, 0],
        ],
    ]
)


def plans(n: int = N, seed: int = SEED) -> dict[str, np.ndarray]:
    """Generate equal family counts without any planning or performance screen."""
    if n < 4 or n % 4:
        raise ValueError("Expected four equal groups")
    rng = np.random.default_rng(seed)
    u = rng.uniform
    pos = u([-2.0, -0.4, -0.3], [-1.5, 0.4, 0.3], (n, 1, 3))
    vel = u([1.8, -0.2, -0.2], [2.2, 0.2, 0.2], (n, 1, 3))
    offset = u(-0.085, 0.085, (n, 2))
    phi = np.deg2rad(u(-56.0, 56.0, n))
    c, s = np.cos(phi), np.sin(phi)
    axes = np.stack([np.stack([c, s], -1), np.stack([-s, c], -1)], 1)
    half = u([0.128, 0.045], [0.183, 0.069], (n, 2))
    group = np.arange(n) % 4
    rng.shuffle(group)
    rect = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
    local = np.empty((n, 31, 2))
    for k in range(3):
        a, b = rect[k : k + 2]
        if k == 1:
            q = np.linspace(-np.pi * 0.5, np.pi * 0.5, 9)[None, :]
            t = 0.5 + u(0.18, 0.39, (n, 1)) * np.sin(q)
            h = u(0.16, 0.88, (n, 1)) * np.cos(q)
            h[:, [0, -1]] = 0.0
        else:
            p = PROFILES[group]
            t, h = p[..., 0], p[..., 1]
            mirror = rng.random((n, 1)) < 0.5
            t = np.where(mirror, 1.0 - t[:, ::-1], t)
            h = np.where(mirror, h[:, ::-1], h)
            t = 0.5 + u(-0.062, 0.062, (n, 1)) + (t - 0.5) * u(0.48, 0.94, (n, 1))
            h = h * u(0.7, 2.03, (n, 1))
        local[:, 10 * k] = a
        local[:, 10 * k + 1 : 10 * k + 10] = (
            a + t[..., None] * (b - a) + h[..., None] * 0.5 * (a + b)
        )
    local[:, -1] = rect[3]
    reflect = rng.random(n) < 0.5
    local[reflect] = local[reflect, ::-1] * [-1, 1]
    verify(local, half)
    world = offset[:, None, :] + local * half[:, None, :] @ axes
    return dict(
        pos=pos.astype("f"),
        vel=vel.astype("f"),
        vertices=world.astype("f"),
        nverts=np.full(n, 31, np.int32),
        sample_id=np.arange(n),
        family=group + 27,
        safe_roll=phi.astype("f"),
        safe_center=offset.astype("f"),
        half=half.astype("f"),
        shape_seed=np.int32(seed),
        dt=np.float32(0.04),
        quat_xyzw=np.broadcast_to(np.array([0, 0, 0, 1], np.float32), (n, 1, 4)),
        thrust=np.zeros((n, 1), np.float32),
    )
