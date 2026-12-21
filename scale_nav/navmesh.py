"""Planar collision and geodesics for the flat Habitat-GS Detour navmeshes."""

from __future__ import annotations

import heapq
import struct
from pathlib import Path

import numpy as np
import shapely as sh
from shapely.ops import nearest_points


def _walkable_mesh(path):
    """Read the Habitat MSET v2 / Detour v7 layout used by ScaleNav.

    See esp/nav/PathFinder.cpp (NavMeshSetHeader, NavMeshTileHeader) and
    DetourNavMesh.h (dtMeshHeader, dtPoly). Reject other formats and floors.
    """
    buf = Path(path).read_bytes()
    # 40-byte set header, 56 bytes of Habitat settings, one 8-byte tile
    # header (32-bit ref), then dtMeshHeader (100 bytes).
    if len(buf) < 204 or struct.unpack_from("<4sii", buf) != (b"TESM", 2, 1):
        raise ValueError("Expected a single-tile Habitat MSET v2 mesh")
    ref, size = struct.unpack_from("<II", buf, 96)
    tile = struct.unpack_from("<4s14i10f", buf, 104)
    if not ref or size != len(buf) - 104 or tile[:2] != (b"VAND", 7) or tile[13] != 0:
        raise ValueError("Invalid Detour tile or unsupported off-mesh connections")
    n_poly, n_vert = tile[6:8]
    if n_poly < 1 or n_vert < 3 or 204 + n_vert * 12 + n_poly * 32 > len(buf):
        raise ValueError("Truncated Detour vertices or polygons")
    xyz = np.frombuffer(buf, dtype="<f4", count=3 * n_vert, offset=204).reshape(-1, 3)
    if not np.isfinite(xyz).all() or np.ptp(xyz[:, 1]) > 1e-5:
        raise ValueError("A single finite, flat floor is required")
    # dtPoly: firstLink, 6 vertex indices, 6 neighbours, flags, vertex count, area/type.
    polygon = struct.Struct("<4x6H12xHBB")
    xz = xyz[:, [0, 2]]
    parts = []
    for i in range(n_poly):
        *indices, flags, count, kind = polygon.unpack_from(buf, 204 + n_vert * 12 + 32 * i)
        if not flags & 1:  # Habitat POLYFLAGS_WALK
            continue
        if kind >> 6 or not 3 <= count <= 6 or max(indices[:count]) >= n_vert:
            raise ValueError(f"Bad Detour polygon {i}")
        part = sh.Polygon(xz[indices[:count]])
        if not part.is_valid:
            raise ValueError(f"Invalid Detour polygon {i}")
        parts.append(part)
    if not parts:
        raise ValueError("No walkable Detour polygons")
    return sh.union_all(parts), float(xyz[0, 1]), float(tile[16])


def _point(xz):
    point = np.asarray(xz, dtype=float)
    if point.shape != (2,) or not np.isfinite(point).all():
        raise ValueError("Expected a finite [x,z] pair")
    return point


def _corners(area):
    """Only reflex vertices of the free space can be interior bends."""
    corners = []
    for ring in (area.exterior, *area.interiors):
        p = np.asarray(ring.coords)[:-1]
        incoming = p - np.roll(p, 1, axis=0)
        outgoing = np.roll(p, -1, axis=0) - p
        turn = incoming[:, 0] * outgoing[:, 1] - incoming[:, 1] * outgoing[:, 0]
        positive = ring.is_ccw != (ring == area.exterior)
        corners.append(p[turn > 0] if positive else p[turn < 0])
    return np.concatenate(corners)


def _visible_path(area, start, end, max_length=np.inf):
    """A* on the continuous polygon visibility graph, generating edges on demand."""
    points = np.vstack([start, end, _corners(area)])
    costs = np.full(len(points), np.inf)
    costs[0] = 0.0
    parents = np.full(len(points), -1, dtype=int)
    visited = np.zeros(len(points), dtype=bool)
    to_goal = np.linalg.norm(points - end, axis=1)
    queue = [(to_goal[0], 0)]
    while queue:
        _, i = heapq.heappop(queue)
        if visited[i]:
            continue
        if i == 1:
            path = []
            while i >= 0:
                path.append(points[i])
                i = parents[i]
            return np.array(path[::-1])
        visited[i] = True
        total = costs[i] + np.linalg.norm(points - points[i], axis=1)
        # The remaining straight distance is a lower bound on every path to the goal.
        indices = np.flatnonzero(~visited & (total < costs) & (total + to_goal <= max_length))
        if not len(indices):
            continue
        segments = np.empty((len(indices), 2, 2))
        segments[:, 0] = points[i]
        segments[:, 1] = points[indices]
        for j in indices[sh.covers(area, sh.linestrings(segments))]:
            costs[j] = total[j]
            parents[j] = i
            heapq.heappush(queue, (costs[j] + to_goal[j], j))
    if np.isfinite(max_length):
        return np.empty((0, 2))
    raise RuntimeError("No visibility path found inside a connected navmesh polygon")


class NavMesh:
    """Query Habitat [x,z] metres. The mesh already accounts for its baked radius."""

    def __init__(self, path):
        self.area, self.floor_y, self.radius = _walkable_mesh(path)
        self.islands = sh.get_parts(self.area)
        sh.prepare(self.area)
        sh.prepare(self.islands)

    def contains(self, xz) -> bool:
        return bool(self.area.covers(sh.Point(_point(xz))))

    def snap(self, xz) -> np.ndarray:
        """Project to the nearest navigable XZ point. Callers impose their own distance cap."""
        p = sh.Point(_point(xz))
        nearest = nearest_points(self.area, p)[0]
        if not self.area.covers(nearest):  # rounding at a slanted edge
            nearest = nearest_points(self.area.buffer(-1e-8), p)[0]
        return np.array(nearest.coords[0])

    def first_collision(self, path_xz) -> int | None:
        """First outside point or endpoint of a segment that exits free space."""
        points = np.asarray(path_xz, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
            raise ValueError("Expected a finite path of shape [n,2]")
        if len(points) == 0:
            return None
        if not self.contains(points[0]):
            return 0
        # Stationary samples are points, not valid LineStrings.
        moves = np.flatnonzero(np.any(points[1:] != points[:-1], axis=1))
        if not len(moves):
            return None
        segments = np.stack((points[moves], points[moves + 1]), axis=1)
        exits = np.flatnonzero(~sh.covers(self.area, sh.linestrings(segments)))
        return int(moves[exits[0]] + 1) if len(exits) else None

    def shortest_path(self, start_xz, end_xz, *, max_length=np.inf) -> np.ndarray:
        """Shortest planar polyline including both endpoints, empty if disconnected or too long."""
        start, end = _point(start_xz), _point(end_xz)
        if np.isnan(max_length) or max_length < 0:
            raise ValueError("Expected a nonnegative maximum length")
        if np.linalg.norm(start - end) > max_length:
            return np.empty((0, 2))
        connected = sh.covers(self.islands, sh.Point(start)) & sh.covers(
            self.islands, sh.Point(end)
        )
        if not connected.any():
            return np.empty((0, 2))
        area = self.islands[connected][0]
        if np.array_equal(start, end) or area.covers(sh.LineString([start, end])):
            return np.array([start, end])
        return _visible_path(area, start, end, max_length)

    def distance(self, start_xz, end_xz) -> float:
        path = self.shortest_path(start_xz, end_xz)
        if not len(path):
            return float("inf")
        return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
