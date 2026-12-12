"""JAX generation, camera and signed distance fields for YOPO-Simple forests."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

TREE = Path("sim2sim/yopo/upstream/Simulator/src/pointcloud/tree.ply")
ARM, PROP = 0.26, 0.062  # YOPO-Simple Controller, Quadrotor.cpp
RADIUS = ARM + PROP
RES = 0.1
VOXEL = 0.2
ORIGIN = (-36.0, -36.0, 0.0)
SDF_ORIGIN = (*ORIGIN[:2], -0.2)
GRID = (720, 720, 150)


def tree_points():
    """Load the frozen CloudCompare binary XYZ asset, never a training set."""
    data = TREE.read_bytes().split(b"end_header\n", 1)[1]
    return jnp.asarray(np.frombuffer(data, "<f4").reshape(227969, 3))


def rotation(angles):
    """Roll, pitch, yaw in radians to camera-to-world rotation (ZYX)."""
    sx, sy, sz = jnp.sin(angles).T
    cx, cy, cz = jnp.cos(angles).T
    return jnp.stack(
        (
            cy * cz,
            cz * sy * sx - sz * cx,
            cz * sy * cx + sz * sx,
            cy * sz,
            sz * sy * sx + cz * cx,
            sz * sy * cx - cz * sx,
            -sy,
            cy * sx,
            cy * cx,
        ),
        -1,
    ).reshape(-1, 3, 3)


@jax.jit
def forest(key, tree):
    """Jitter one independently rotated and scaled tree per 4 m cell (maps.cpp)."""
    params = jax.random.uniform(key, (225, 6))
    cells = jnp.indices((15, 15)).reshape(2, -1).T
    xy = 4 * (cells + params[:, :2]) - 30
    transform = rotation(params[:, 3:] * jnp.deg2rad(jnp.array([10.0, 10.0, 360.0])))
    transform *= 0.5 + params[:, 2, None, None] * 0.5
    centers = jnp.pad(xy, ((0, 0), (0, 1)))

    def place(grid, group):
        # Groups keep residual memory bounded when building 51 million points per map.
        xyz = jnp.einsum("tij,nj->tni", transform[group], tree) + centers[group, None, :]
        ijk = jnp.floor((xyz.reshape(-1, 3) - jnp.array(ORIGIN)) / RES).astype(jnp.int32)
        ijk = jnp.where(ijk < 0, jnp.array(GRID), ijk)
        return grid.at[tuple(ijk.T)].set(True, mode="drop"), None

    empty = jnp.zeros(GRID, bool)
    occupancy, _ = jax.lax.scan(place, empty, jnp.arange(225).reshape(-1, 9))
    return occupancy.at[:, :, 0].set(True)


@jax.jit
def columns(key):
    """Surface-only pillars as in YOPO's randomMapGenerate (maze_type 2)."""
    values = jax.random.uniform(key, (100, 4))
    centers = jnp.floor((values[:, :2] * 60 + 6) / RES).astype(jnp.int32)
    half_width = jnp.ceil((values[:, 2] * 0.9 + 0.6) / RES).astype(jnp.int32) // 2
    height = jnp.ceil(values[:, 3] * 15 / RES).astype(jnp.int32)
    dx, dy, dz = jnp.indices((14, 14, 150)).reshape(3, -1)
    w, h = 2 * half_width[:, None], height[:, None]
    inside = (dx < w) & (dy < w) & (dz < h)
    surface = (dx == 0) | (dx == w - 1) | (dy == 0) | (dy == w - 1) | (dz == 0) | (dz == h - 1)
    i = centers[:, 0, None] + dx - w // 2
    j = centers[:, 1, None] + dy - w // 2
    k = jnp.where(inside & surface, dz, GRID[2])
    grid = jnp.zeros(GRID, bool).at[i, j, k].set(True, mode="drop")
    return grid.at[:, :, 0].set(True)


def edt(mask):
    """Exact separable squared Euclidean distance transform (grid units)."""
    cost = jnp.where(mask, 0.0, jnp.inf)
    # min_i f(i)+(x-i)^2. Tile lines to avoid materializing a full extra grid dimension.
    for axis, n in enumerate(mask.shape):
        x = jnp.arange(n, dtype=jnp.float32)
        delta2 = (x[:, None] - x[None]) ** 2
        lines = jnp.moveaxis(cost, axis, -1)

        def transform(line):
            return (line + delta2).min(-1)

        result = jax.lax.map(transform, lines.reshape(-1, n), batch_size=256)
        cost = jnp.moveaxis(result.reshape(lines.shape), -1, axis)
    return jnp.sqrt(cost)


@jax.jit
def build_esdf(occupancy):
    """Bin 0.1 m point voxels to 0.2 m. Pad below/above per traj_opt.yaml."""
    nx, ny, nz = occupancy.shape
    coarse = occupancy.reshape(nx // 2, 2, ny // 2, 2, nz // 2, 2).any((1, 3, 5))
    mask = jnp.pad(coarse, ((0, 0), (0, 0), (1, 30)))
    return VOXEL * (edt(mask) - edt(~mask))


def query_esdf(fields, ids, points):
    """Trilinear query of [maps,X,Y,Z] with YOPO's per-batch crop and grid clamp."""
    shape = jnp.array(fields.shape[1:])
    grid = (points - jnp.array(SDF_ORIGIN)) / VOXEL
    lower = grid.min(1).astype(jnp.int32)
    upper = grid.max(1).astype(jnp.int32)
    half = (upper - lower).max(0) // 2 + 5
    span = jnp.minimum(2 * half, shape)
    offset = jnp.clip((lower + upper) // 2 - half, 0, shape - span)
    grid = offset[:, None] + jnp.clip(
        grid - offset[:, None], 0.005 * (span - 1), 0.995 * (span - 1)
    )
    cell = jnp.floor(grid).astype(jnp.int32)
    dx = grid - cell
    corners = jnp.indices((2, 2, 2)).reshape(3, -1).T
    i, j, k = jnp.moveaxis(cell[:, :, None, :] + corners, -1, 0)
    samples = fields[ids[:, None, None], i, j, k]
    weight = jnp.where(corners, dx[:, :, None, :], 1.0 - dx[:, :, None, :]).prod(-1)
    return (samples * weight).sum(-1)


def camera_rays():
    """YOPO camera, 160x90, forward depth in metres (not slant distance)."""
    v, u = jnp.indices((90, 160), dtype=jnp.float32)
    return jnp.stack((jnp.ones_like(u), (80 - u) / 80, (45 - v) / 80), -1).reshape(-1, 3)


@jax.jit
def render(occupancy, pos, rot):
    """YOPO CUDA camera semantics in JAX. Mirror x/y, floor occupied, open sky."""
    rays = jnp.einsum("bij,nj->bni", rot, camera_rays())
    origin = (pos[:, None, :] - jnp.array(ORIGIN)) / RES
    shape = jnp.array(occupancy.shape)
    period = 2 * (shape[:2] - 1)

    def step(i, depth):
        vox = jnp.floor(origin + (0.5 * i) * rays).astype(jnp.int32)
        xy = vox[..., :2] % period
        xy = jnp.minimum(xy, period - xy)
        z = vox[..., 2]
        hit = (z <= 0) | (
            (z < shape[2]) & occupancy[xy[..., 0], xy[..., 1], z.clip(0, shape[2] - 1)]
        )
        forward = ((vox + 0.5 - origin) * rot[:, None, :, 0]).sum(-1) * RES
        return jnp.where(hit & (depth == 20.0), forward, depth)

    depth = jax.lax.fori_loop(1, 401, step, jnp.full(rays.shape[:2], 20.0))
    # cv2.INTER_NEAREST 90 -> 96
    return depth.reshape(-1, 90, 160)[:, jnp.arange(96) * 90 // 96, :].clip(0, 20)


def sample_pose(key, grid, count):
    """Uniform free poses with a 0.5 m nearest voxel-centre sampling exclusion."""
    p_key, r_key = jax.random.split(key)
    lo, hi = jnp.array([-20.0, -20.0, 0.5]), jnp.array([20.0, 20.0, 4.0])
    candidates = jax.random.uniform(p_key, (count * 2, 3), minval=lo, maxval=hi)
    cell = (candidates - jnp.array(ORIGIN)) / RES
    offsets = jnp.indices((11, 11, 11)).reshape(3, -1).T - 5

    def is_free(c):
        idx = c.astype(jnp.int32) + offsets
        return ~jnp.any(grid[tuple(idx.T)] & (((idx + 0.5 - c) ** 2).sum(-1) < 25.0))

    valid = jax.lax.map(is_free, cell, batch_size=256)
    pos = candidates[jnp.nonzero(valid, size=count)[0]]
    angles = jax.random.normal(r_key, (count, 3)) * jnp.deg2rad(10.0)
    yaw = jax.random.uniform(jax.random.fold_in(r_key, 1), (count,), maxval=2 * jnp.pi)
    return pos, rotation(angles.at[:, 2].set(yaw)), valid.sum()
