"""A simulator-only range sensor using the very same free space as the sweep test.

Detour has already eroded walkable space by the baked radius. These are distances
to the boundary for the *centre*, not hardware readings or distances to the wall.
"""

import numpy as np

from scale_nav.tof import BODY_RAYS, MAX_RANGE_M


def boundaries(area):
    edges = []
    for poly in getattr(area, "geoms", [area]):
        for ring in (poly.exterior, *poly.interiors):
            p = np.asarray(ring.coords)
            edges.append(np.stack([p[:-1], p[1:]], axis=1))
    return np.concatenate(edges)


def cast(edges, origin, directions):
    """Nearest forward intersection with a polygon including holes, in horizontal metres."""
    p = edges[:, 0] - origin
    e = edges[:, 1] - edges[:, 0]
    dx, dz = directions.T[:, :, None]
    det = dx * e[:, 1] - dz * e[:, 0]
    valid = np.abs(det) > 1e-12
    inv = np.divide(1.0, det, out=np.zeros_like(det, dtype=float), where=valid)
    t = (p[:, 0] * e[:, 1] - p[:, 1] * e[:, 0]) * inv
    k = (p[:, 0] * dz - p[:, 1] * dx) * inv
    keep = valid & (k >= -1e-10) & (k <= 1.0 + 1e-10) & (t >= -1e-10)
    return np.min(t, axis=1, where=keep, initial=MAX_RANGE_M).clip(0, MAX_RANGE_M)


class ClearanceSensor:
    """Extrude the swept XZ free-space boundary vertically, retaining four physical FoVs."""

    def __init__(self, mesh):
        self.edges = boundaries(mesh.area)
        self.lo = self.edges.min(1)
        self.hi = self.edges.max(1)
        rays = BODY_RAYS[:, :, :, :2].astype(float)
        self.horizontal = np.linalg.norm(rays, axis=-1)
        flat = rays[:, 0].reshape(-1, 2)
        self.directions = flat / np.linalg.norm(flat, axis=-1, keepdims=True)

    def sense(self, world):
        x, y, z, yaw = np.asarray(world, dtype=float)
        if not np.isfinite([x, y, z, yaw]).all():
            raise ValueError("Non-finite sensor pose")
        origin = np.array([x, -y])
        c, s = np.cos(yaw), np.sin(yaw)
        dirs = self.directions @ np.array([[c, -s], [-s, -c]])
        inside = (self.lo <= origin + MAX_RANGE_M) & (self.hi >= origin - MAX_RANGE_M)
        horizontal = cast(self.edges[inside.all(axis=1)], origin, dirs)
        return np.minimum(MAX_RANGE_M, horizontal.reshape(4, 1, 8) / self.horizontal).astype(
            np.float32
        )


class NearFieldSensor:
    """Preserve splat ranges, conservatively cap returns within three 4 Hz commands."""

    def __init__(self, mesh, splats):
        self.clearance = ClearanceSensor(mesh)
        self.splats = splats

    def sense(self, world):
        d = self.clearance.sense(world)
        raw = self.splats.sense(world)
        return np.where(d <= 0.42, np.minimum(d, raw), raw)
