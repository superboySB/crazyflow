"""Metric Z-up Gaussian scenes and a JAX RGB-D camera for Crazyflow.

The offline readers return NumPy pytrees. The optical path is JIT/vmap compatible
and independent of the collision representation.
"""

from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.special import expit

from .world import FAR, HEIGHT, SKY, WIDTH


class Splats(NamedTuple):
    means: np.ndarray  # N x 3, metres
    cov: np.ndarray  # N x 3 x 3, world covariance in square metres
    rgb: np.ndarray  # N x 3, SH DC converted to RGB
    alpha: np.ndarray  # N
    sh: np.ndarray  # N x (0, 3, 8 or 15) x 3, higher order coefficients
    fog: np.ndarray  # scalar extinction coefficient for procedural scenes
    rgb_range: float = FAR  # depth saturates at FAR independently


def _vertices(path):
    """Read scalar vertex fields. Memory-map binary files, including large scenes."""
    types = {
        "float": "f4",
        "float32": "f4",
        "double": "f8",
        "float64": "f8",
        "uchar": "u1",
        "uint8": "u1",
        "int": "i4",
        "int32": "i4",
    }
    with Path(path).open("rb") as src:
        if src.readline().strip() != b"ply":
            raise ValueError("Expected a PLY file")
        fmt, element, n, fields = None, None, 0, []
        while line := src.readline():
            tokens = line.decode("ascii").split()
            if not tokens:
                continue
            if tokens[0] == "format":
                fmt = tokens[1]
            elif tokens[0] == "element":
                if element is None and tokens[1] != "vertex":
                    raise ValueError("Expected vertex as first PLY element")
                element = tokens[1]
                if element == "vertex":
                    n = int(tokens[2])
            elif tokens[0] == "property" and element == "vertex":
                if tokens[1] not in types:
                    raise ValueError(f"Unsupported vertex type {tokens[1]}")
                fields.append((tokens[2], types[tokens[1]]))
            elif tokens[0] == "end_header":
                break
        else:
            raise ValueError("Truncated PLY header")
        if n < 1 or not fields:
            raise ValueError("Expected nonempty vertex data")
        dtype = np.dtype(fields)
        if fmt == "ascii":
            data = np.loadtxt(src, dtype=dtype, max_rows=n, ndmin=1)
            if len(data) != n:
                raise ValueError("Truncated PLY body")
            return data
        if fmt not in ("binary_little_endian", "binary_big_endian"):
            raise ValueError(f"Unsupported PLY format {fmt}")
        dtype = dtype.newbyteorder("<" if fmt == "binary_little_endian" else ">")
        return np.memmap(src, dtype=dtype, mode="r", offset=src.tell(), shape=(n,))


def load_ply(path, *, bounds=None, max_points=32768, rgb_range=100.0) -> Splats:
    """Load Graphdeco PLY. Crop by centre, then importance-sample large clouds."""
    vertices = _vertices(path)

    def names(prefix, count):
        return [f"{prefix}_{i}" for i in range(count)]

    fields = vertices.dtype.names
    required = [*"xyz", "opacity", *names("f_dc", 3), *names("scale", 3), *names("rot", 4)]
    n_rest = sum(k.startswith("f_rest_") for k in fields)
    missing = set(required + names("f_rest", n_rest)) - set(fields)
    if missing or n_rest not in (0, 9, 24, 45):
        raise ValueError(f"Expected SH degree 0–3 Gaussian PLY, missing fields {sorted(missing)}")
    if max_points is not None and max_points < 1:
        raise ValueError("max_points must be positive or None")
    if not np.isfinite(rgb_range) or rgb_range < FAR:
        raise ValueError(f"RGB range must be finite and at least {FAR} m")
    keep = np.ones(len(vertices), dtype=bool)
    if bounds is not None:
        bounds = np.asarray(bounds)
        if bounds.shape != (2, 3) or not np.all(bounds[0] < bounds[1]):
            raise ValueError("Expected [[xmin,ymin,zmin],[xmax,ymax,zmax]]")
        for key, (lo, hi) in zip("xyz", bounds.T):
            keep &= (vertices[key] >= lo) & (vertices[key] <= hi)
    selected = np.flatnonzero(keep)
    if not len(selected):
        raise ValueError("No Gaussians in these bounds")

    def read(cols):
        return np.stack([vertices[k][selected] for k in cols], axis=1).astype(np.float32)

    alpha = expit(vertices["opacity"][selected]).astype(np.float32)
    scales = np.exp(read(names("scale", 3)))
    if not np.isfinite(alpha).all() or not np.isfinite(scales).all():
        raise ValueError("Non-finite opacity or scale in Gaussian PLY")
    if max_points is not None and len(selected) > max_points:
        # Weighted sampling without replacement. Keep some detail in small splats.
        weight = (alpha + 1e-4) * np.linalg.norm(scales, axis=1).clip(0.01, 0.5)
        rank = np.random.default_rng(0).exponential(size=len(weight)) / weight
        ix = np.sort(np.argpartition(rank, max_points)[:max_points])
        selected, alpha, scales = selected[ix], alpha[ix], scales[ix]
    means = read("xyz")
    axes = Rotation.from_quat(read(names("rot", 4)), scalar_first=True).as_matrix()
    axes *= scales[:, None, :]
    cov = (axes @ axes.mT).astype(np.float32)
    rgb = 0.5 + 0.28209479177387814 * read(names("f_dc", 3))
    sh = np.empty((len(selected), 0, 3), np.float32)
    if n_rest:
        sh = read(names("f_rest", n_rest)).reshape(len(selected), 3, -1).mT
    if not all(np.isfinite(x).all() for x in (means, cov, rgb, sh)):
        raise ValueError("Non-finite Gaussian position, covariance or colour")
    return Splats(means, cov, rgb, alpha, sh, np.float32(0.0), np.float32(rgb_range))


def proxy_boxes(data: Splats, *, min_alpha=0.5, sigma=1.5) -> np.ndarray:
    """Axis-aligned bounds of the chosen covariance ellipsoids; excludes padding."""
    if not 0 <= min_alpha <= 1 or not sigma > 0:
        raise ValueError("Expected 0 <= min_alpha <= 1 and positive sigma")
    keep = (data.alpha >= min_alpha) & (data.alpha > 0)
    extent = sigma * np.sqrt(np.diagonal(data.cov, axis1=1, axis2=2))
    return np.concatenate((data.means, extent, np.clip(data.rgb, 0, 1)), axis=1)[keep]


def sample_boxes(boxes, key, count=4096) -> Splats:
    """Sample a fixed-size cloud on box surfaces in JAX. Reuse it for both views."""
    boxes = jnp.asarray(boxes, dtype=jnp.float32)
    if boxes.ndim != 2 or boxes.shape[1] != 9:
        raise ValueError("Expected N x 9 boxes")
    if not len(boxes) or count < 6 * len(boxes):
        raise ValueError("Need at least one box and six samples per box")
    # Find a common grid spacing that fits the budget. A narrow pole still gets
    # a whole column on each face. Zero-size boxes are ignored as padding.
    faces = jnp.arange(6 * len(boxes))
    normals = faces // 2 % 3
    tangents = (normals[:, None] + jnp.array([1, 2])) % 3
    half = boxes[faces // 6, 3:6]
    widths = 2 * jnp.take_along_axis(half, tangents, axis=1)
    active = (half > 0).all(1)

    def grid(step):
        size = jnp.maximum(1, jnp.rint(widths / step).astype(jnp.int32))
        return jnp.where(active[:, None], size, 0)

    def bisect(_, interval):
        lo, hi = interval
        mid = (lo + hi) / 2
        fits = grid(mid).prod(1).sum() <= count
        return jnp.where(fits, lo, mid), jnp.where(fits, mid, hi)

    _, step = jax.lax.fori_loop(0, 20, bisect, (0.0, jnp.maximum(1.0, widths.max())))
    shape = grid(step)
    ends = jnp.cumsum(shape.prod(1))
    slot = jnp.arange(count)
    face = jnp.searchsorted(ends, slot, side="right").clip(max=len(faces) - 1)
    box = boxes[face // 6]
    normal = normals[face]
    uv = tangents[face]
    size = shape[face].clip(min=1)
    index = slot - (ends[face] - size.prod(1))
    coords = jnp.stack((index // size[:, 1], index % size[:, 1]), 1) + 0.5
    pitch = widths[face] / size
    # Centre every Gaussian in a cell, with a 15 mm standard deviation normal
    # to the surface. Diagonal covariances here follow the axis-aligned faces.
    axes = jnp.arange(3)
    basis = (axes == uv[..., None]).astype(jnp.float32)
    tangent = ((coords - size / 2) * pitch)[..., None]
    side = (2 * (face % 2) - 1)[:, None] * (axes == normal[:, None])
    means = box[:, :3] + box[:, 3:6] * side + (basis * tangent).sum(1)
    variance = 0.015**2 * jnp.abs(side) + (basis * (pitch[..., None] * 0.58) ** 2).sum(1)
    cov = jnp.eye(3) * variance[..., None]
    checker = jnp.floor(jnp.take_along_axis(means, uv, axis=1) * 2).sum(1) % 2
    light = jnp.array([0.9, 0.75, 1.0])[normal]
    shade = light * (0.80 + 0.20 * checker + 0.04 * jax.random.normal(key, (count,)))
    rgb = (box[:, 6:] * shade[:, None]).clip(0, 1)
    alpha = jnp.where(slot < ends[-1], 0.995, 0.0)
    return Splats(means, cov, rgb, alpha, jnp.empty((count, 0, 3)), jnp.asarray(0.055))


_sample = jax.jit(sample_boxes, static_argnames=("count",))


def from_boxes(boxes, seed=0, *, count=4096) -> Splats:
    """Host convenience wrapper returning NumPy arrays for one world."""
    return jax.tree.map(np.asarray, _sample(boxes, jax.random.key(seed), count=count))


def _colors(data, relative):
    """Real SH in the usual Graphdeco order, viewed from the camera."""
    if data.sh.shape[1] == 0:
        return data.rgb
    x, y, z = (relative / jnp.maximum(jnp.linalg.norm(relative, axis=1, keepdims=True), 1e-6)).T
    basis = [-0.488603 * y, 0.488603 * z, -0.488603 * x]
    if data.sh.shape[1] >= 8:
        basis += [
            1.092548 * x * y,
            -1.092548 * y * z,
            0.315392 * (3 * z * z - 1),
            -1.092548 * x * z,
            0.546274 * (x * x - y * y),
        ]
    if data.sh.shape[1] == 15:
        basis += [
            -0.590044 * y * (3 * x * x - y * y),
            2.890611 * x * y * z,
            -0.457046 * y * (5 * z * z - 1),
            0.373176 * z * (5 * z * z - 3),
            -0.457046 * x * (5 * z * z - 1),
            1.445306 * z * (x * x - y * y),
            -0.590044 * x * (x * x - 3 * y * y),
        ]
    return (data.rgb + jnp.einsum("nk,nkc->nc", jnp.stack(basis, axis=1), data.sh)).clip(0, 1)


def _project(data, pos, rot):
    """Project world covariances through the pinhole Jacobian at each splat centre."""
    delta = data.means - pos
    xyz = delta @ rot
    z = xyz[:, 0]
    f = WIDTH / 2
    inv = 1.0 / jnp.maximum(z[:, None], 0.04)
    uv = -xyz[:, 1:] * inv
    centre = uv * f + jnp.array([WIDTH / 2, HEIGHT / 2])
    # Clamp only the Jacobian's off-screen lever arm, never the projected centre.
    axes = jnp.broadcast_to(jnp.eye(2), (len(z), 2, 2))
    jac = -f * inv[..., None] * jnp.concatenate([uv.clip(-1.3, 1.3)[..., None], axes], -1)
    view = jac @ rot.T
    cov = view @ data.cov @ view.mT + 0.3 * jnp.eye(2)
    a, b, c = cov[:, 0, 0], cov[:, 0, 1], cov[:, 1, 1]
    conic = jnp.stack((c, -2 * b, a), axis=1) / (a * c - b * b).clip(1e-8)[:, None]
    radius = 3 * jnp.sqrt(jnp.stack((a, c), axis=1))
    visible = (jnp.abs(uv) <= jnp.array([1.4, 0.9])).all(-1)
    alpha = jnp.where((z > 0.04) & (z < data.rgb_range) & visible, data.alpha, 0.0)
    sky = jnp.asarray(SKY)
    colors = sky + (_colors(data, delta) - sky) * jnp.exp(-data.fog * z.clip(0)[:, None])
    features = jnp.concatenate([colors, z[:, None]], axis=1)
    order = jnp.argsort(z)
    return (x[order] for x in (centre, radius, conic, alpha, features))


def render(data: Splats, pos, rot, *, pose_grad=False):
    """Render one FLU camera, returning [48,80,3] RGB and [48,80] optical depth.

    Compact depth-ordered candidates per 8x8 tile. A dynamic number of 64-splat
    blocks is processed, so crowded tiles are never truncated. Set pose_grad=True
    for reverse-mode differentiation with static loop bounds.
    """
    centre, radius, conic, alpha, features = _project(data, pos, rot)
    n = len(centre)
    tile, chunk = 8, min(64, n)
    ty, tx = HEIGHT // tile, WIDTH // tile
    tiles = jnp.indices((ty, tx))[::-1].reshape(2, -1).T * tile
    pixels = tiles[:, None, :] + jnp.indices((tile, tile))[::-1].reshape(2, -1).T + 0.5
    lower, upper = centre - radius, centre + radius
    overlap = (lower < tiles[:, None, :] + tile) & (upper > tiles[:, None, :])
    mask = overlap.all(-1) & (alpha > 0)
    lengths = mask.sum(axis=1)
    padded = (n + chunk - 1) // chunk * chunk
    indices = jax.vmap(lambda m: jnp.nonzero(m, size=padded)[0])(mask)

    def blend(i, state):
        accum, trans = state
        idx = jax.lax.dynamic_slice_in_dim(indices, i * chunk, chunk, axis=1)
        valid = i * chunk + jnp.arange(chunk) < lengths[:, None]
        d = pixels[:, :, None, :] - centre[idx][:, None, :, :]
        dx, dy = d[..., 0], d[..., 1]
        q = conic[idx][:, None]
        r2 = q[..., 0] * dx * dx + q[..., 1] * dx * dy + q[..., 2] * dy * dy
        opacity = jnp.where(valid[:, None] & (r2 <= 9), alpha[idx][:, None] * jnp.exp(-0.5 * r2), 0)
        remain = jnp.cumprod(1.0 - opacity.clip(0, 0.999), axis=2)
        weights = jnp.diff(remain, axis=2, prepend=1.0) * -trans[..., None]
        return accum + weights @ features[idx], trans * remain[..., -1]

    shape = (ty * tx, tile * tile)
    init = jnp.zeros((*shape, 4)), jnp.ones(shape)
    blocks = (lengths.max() + chunk - 1) // chunk
    if pose_grad:

        def step(i, state):
            return jax.lax.cond(i < blocks, lambda x: blend(i, x), lambda x: x, state)

        accum, trans = jax.lax.fori_loop(0, padded // chunk, jax.checkpoint(step), init)
    else:
        accum, trans = jax.lax.fori_loop(0, blocks, blend, init)
    rgb = accum[..., :3] + trans[..., None] * jnp.asarray(SKY)
    depth = jnp.where(trans <= 0.5, accum[..., 3] / (1 - trans).clip(1e-6), FAR)

    def untile(x):
        return (
            x.reshape(ty, tx, tile, tile, *x.shape[2:])
            .swapaxes(1, 2)
            .reshape(HEIGHT, WIDTH, *x.shape[2:])
        )

    return untile(rgb).clip(0, 1), untile(depth).clip(0, FAR)
