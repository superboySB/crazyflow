"""Four simulated 8x8 range arrays mounted at the Crazyflow body center.

This is a geometric approximation of a level ToF rig. Each zone uses one
pinhole ray. No reflectance, multipath, noise or temporal filtering is modeled.
All geometry comes from the static splats of scale_nav.render.Camera.
"""

from itertools import chain

import numpy as np

MAX_RANGE_M = 4.0
DIAGONAL_FOV_DEG = 65.0
_HALF_SIDE = np.tan(np.deg2rad(DIAGONAL_FOV_DEG / 2)) / np.sqrt(2)
FOV_DEG = float(2 * np.rad2deg(np.arctan(_HALF_SIDE)))
_VOXEL_M = 0.04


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
# Half-voxel steps measured in voxel units, starting just ahead of the sensor.
_STEPS = np.arange(0.5, MAX_RANGE_M / _VOXEL_M, 0.5, dtype=np.float32)


def _surfaces(splats):
    """Sample opaque splat centers and the tangent planes of wide splats."""
    from scipy.spatial.transform import Rotation

    xyz = np.asarray(splats.means, dtype=np.float32)
    logits = np.asarray(splats.logit_opacities)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or logits.shape != (len(xyz),):
        raise ValueError("Expected (N,3) Gaussian centers and (N,) opacity logits")
    keep = (logits >= 0) & np.isfinite(xyz).all(axis=1)  # sigmoid(logit) >= 0.5
    points = xyz[keep]
    yield points
    if not len(points):
        return

    # A single center misses broad smooth surfaces. Sample up to one sigma
    # on the two widest local axes. Cap each extension at 12 cm to limit
    # spurious occupancy from very elongated or poorly reconstructed splats.
    log_scales = np.asarray(splats.log_scales)[keep]
    broad = np.max(log_scales, axis=1) >= np.log(_VOXEL_M)
    if not broad.any():
        return
    centers = points[broad]
    quats = np.asarray(splats.quats)[keep][broad]
    axes = Rotation.from_quat(quats, scalar_first=True).as_matrix().astype(np.float32)
    scales = np.exp(np.minimum(log_scales[broad], 0.0))
    order = np.argsort(scales, axis=1)[:, -2:]
    rows = np.arange(len(centers))
    a, b = order.T
    da, db = axes[rows, :, a] * _VOXEL_M, axes[rows, :, b] * _VOXEL_M
    sa, sb = scales[rows, a], scales[rows, b]
    for i in range(4):
        for j in range(0 if i else 1, 4):
            valid = (sa >= i * _VOXEL_M) & (sb >= j * _VOXEL_M)
            if not valid.any():
                continue
            center = centers[valid]
            u, v = i * da[valid], j * db[valid]
            yield center + u + v
            yield center - u - v
            if i and j:
                yield center + u - v
                yield center - u + v


class ToFSensor:
    """Reusable static scene voxelization. Construct once per loaded Camera."""

    def __init__(self, camera):
        # Store occupied vertical columns only. The grid uses native Habitat
        # (x,z) columns and y height. Column zero and a one-cell border are
        # empty to ensure that samples outside the scene always miss.
        surfaces = _surfaces(camera.splats)
        centers = next(surfaces)
        if not len(centers):
            self._columns = np.zeros((1, 1), dtype=np.int32)
            self._occupied = np.zeros((1, 1), dtype=bool)
            self._origin = np.zeros(3, np.float32)
            return
        self._origin = np.floor(centers.min(0) / _VOXEL_M) - 6
        nx, ny, nz = (np.floor(centers.max(0) / _VOXEL_M) - self._origin).astype(int) + 7
        self._columns = np.zeros((nx, nz), dtype=np.int32)
        indices = []
        for points in chain((centers,), surfaces):
            x, y, z = (points / _VOXEL_M - self._origin).astype(np.int32).T
            self._columns[x, z] = 1
            indices.append((x, y, z))
        x, z = np.nonzero(self._columns)
        self._columns[x, z] = np.arange(1, len(x) + 1, dtype=np.int32)
        self._occupied = np.zeros((len(x) + 1, ny), dtype=bool)
        for x, y, z in indices:
            self._occupied[self._columns[x, z], y] = True

    def sense(self, world):
        """Return (4,8,8) Euclidean ranges in metres, 4 m on a miss.

        world is Crazyflow [x,y,z,yaw] with absolute height and yaw in radians.
        Images are top to bottom and left to right, front/right/rear/left.
        """
        pose = np.asarray(world, dtype=float)
        if pose.shape != (4,) or not np.isfinite(pose).all():
            raise ValueError("Expected a finite Crazyflow world pose [x,y,z,yaw]")
        x, y, z, yaw = pose
        # Rotate the rig by the body yaw, then map CF [x,y,z] to Habitat [x,z,-y].
        c, s = np.float32(np.cos(yaw)), np.float32(np.sin(yaw))
        f, l, u = BODY_RAYS.reshape(-1, 3).T
        origin = np.array([x, z, -y], np.float32) / _VOXEL_M - self._origin

        def indices(axis, direction, size):
            coord = origin[axis] + direction[:, None] * _STEPS
            return np.clip(coord, 0, size - 1).astype(np.int32)

        ix = indices(0, c * f - s * l, self._columns.shape[0])
        iz = indices(2, -s * f - c * l, self._columns.shape[1])
        iy = indices(1, u, self._occupied.shape[1])
        hits = self._occupied[self._columns[ix, iz], iy]
        first = _STEPS[hits.argmax(axis=1)] * _VOXEL_M
        first[~hits.any(axis=1)] = MAX_RANGE_M
        return first.reshape(4, 8, 8)
