"""Directions and range limit for four simulated 8x8 sensors. See clearance.py."""

import numpy as np

MAX_RANGE_M = 4.0
DIAGONAL_FOV_DEG = 65.0
_HALF_SIDE = np.tan(np.deg2rad(DIAGONAL_FOV_DEG / 2)) / np.sqrt(2)
FOV_DEG = float(2 * np.rad2deg(np.arctan(_HALF_SIDE)))


def _body_rays():
    # Each sensor sees a square image. Use zone centers, not the outer corners.
    uv = (np.arange(8) - 3.5) * (_HALF_SIDE / 4)
    u, v = np.meshgrid(uv, uv)
    forward = np.ones_like(u)
    rays = np.stack(
        [
            np.stack([forward, -u, -v], axis=-1),
            np.stack([-u, -forward, -v], axis=-1),
            np.stack([-forward, u, -v], axis=-1),
            np.stack([u, forward, -v], axis=-1),
        ]
    )
    return (rays / np.linalg.norm(rays, axis=-1, keepdims=True)).astype(np.float32)


# Body axes +X forward, +Y left, +Z up. Order front, right, rear, left.
BODY_RAYS = _body_rays()
BODY_RAYS.flags.writeable = False
