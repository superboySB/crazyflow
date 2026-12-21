"""Fresh 7.4 to 10.4 cm high slits with independent swept lobes on the long edges."""

import numpy as np

from flight.sealed import verify

SEED = 697435
ENVIRONMENT = 7403
NAMES = ("three scallops", "five scallops", "paired bulbs", "raised horns")


def plans(n: int = 2048, seed: int = SEED) -> dict[str, np.ndarray]:
    """Draw all profiles once with a static witness and no trajectory filtering."""
    if n < 4 or n % 4:
        raise ValueError("Need balanced families")
    rng = np.random.default_rng(seed)
    u = rng.uniform
    pos = u([-2.0, -0.4, -0.3], [-1.5, 0.4, 0.3], (n, 1, 3))
    vel = u([1.8, -0.2, -0.2], [2.2, 0.2, 0.2], (n, 1, 3))
    center = u(-0.085, 0.085, (n, 2))
    roll = np.deg2rad(u(-55.0, 55.0, n))
    c, s = np.cos(roll), np.sin(roll)
    basis = np.stack((np.stack((c, s), -1), np.stack((-s, c), -1)), 1)
    half = u([0.132, 0.037], [0.182, 0.052], (n, 2))
    groups = np.arange(n) % 4
    rng.shuffle(groups)
    local = np.empty((n, 32, 2))
    angle = np.linspace(0.0, np.pi, 14)
    q = np.linspace(0.0, 1.0, 14)
    for side, sign in ((0, 1.0), (1, -1.0)):
        t = u(-0.09, 0.09, (n, 1)) + u(0.68, 0.90, (n, 1)) * (2 * q - 1)
        phase = u(-0.25, 0.25, (n, 1))
        count = np.where(groups < 2, 3 + groups * 2, 2)[:, None]
        wave = (0.5 - 0.5 * np.cos(2 * (count * angle + phase))) ** 0.67
        horns = np.exp(-(((q - 0.23) / 0.085) ** 2)) + np.exp(-(((q - 0.77) / 0.085) ** 2))
        h = np.where((groups == 3)[:, None], horns, wave)
        h = h * u(0.52, 2.45, (n, 1)) * (1 + 0.32 * np.cos(angle) * u(-1.0, 1.0, (n, 1)))
        h[:, [0, -1]] = 0.0
        mask = groups == 2
        # The first and second six-vertex bulbs each expand back over their neck.
        t[mask] = np.array(
            [
                -0.86,
                -0.63,
                -0.81,
                -0.49,
                -0.14,
                -0.29,
                -0.25,
                0.19,
                0.24,
                0.10,
                0.55,
                0.89,
                0.64,
                0.82,
            ]
        ) + u(-0.055, 0.055, (int(mask.sum()), 1))
        h[mask] = np.array(
            [0.0, 0.32, 0.85, 1.0, 0.87, 0.35, 0.05, 0.04, 0.48, 0.79, 0.93, 0.86, 0.29, 0.0]
        ) * u(0.72, 2.31, (int(mask.sum()), 1))
        # Retain a strict margin to the two long straight side edges.
        t[mask, 0] = -0.92
        t[mask, -1] = 0.96
        a = 16 * side
        local[:, a] = [-sign, -sign]
        local[:, a + 1 : a + 15] = sign * np.stack([t, -1.0 - h], -1)
        local[:, a + 15] = [sign, -sign]
    verify(local, half)
    v = center[:, None, :] + local * half[:, None, :] @ basis
    return dict(
        pos=pos.astype("f"),
        vel=vel.astype("f"),
        vertices=v.astype("f"),
        nverts=np.full(n, 32, np.int32),
        shape_seed=np.int32(seed),
        family=groups + 31,
        sample_id=np.arange(n),
        safe_center=center.astype("f"),
        safe_roll=roll.astype("f"),
        half=half.astype("f"),
    )
