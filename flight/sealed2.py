"""Independent non-star-shaped aperture test. Templates specify topology, not coordinates."""

import argparse
from pathlib import Path

import numpy as np

from .sealed import verify

SEED = 746133
ENVIRONMENT = 3403
N = 2048
NAMES = ("spiral", "double-return", "comb", "chambers")
# # means open. Columns [2,9) and rows [3,6) give an internal rectangle.
# One-cell passages at the perimeter are intentional, not guaranteed routes.
_TEMPLATES = (
    (
        "###########",
        "#.........#",
        "#.........#",
        "#.#######.#",
        "#.#######.#",
        "#.#######.#",
        "#.......#.#",
        "#########.#",
        "..........#",
    ),
    (
        "#########..",
        "#.......#..",
        "#.......#..",
        "..#######..",
        "..#######..",
        "..#######..",
        "..#.......#",
        "..#.......#",
        "..#########",
    ),
    (
        "###..#..##.",
        "..#..#..#..",
        "..#..#..#..",
        "..#######..",
        "..#######..",
        "..#######..",
        "...#...#...",
        "...#...#...",
        ".###...####",
    ),
    (
        "######.####",
        "######.####",
        ".....#.#...",
        "..#######..",
        "..#######..",
        "..#######..",
        "..#........",
        "..#########",
        "........###",
    ),
)


def outline(template: tuple[str, ...]) -> np.ndarray:
    """Cancel interior edges, then require a single unambiguous CCW boundary."""
    cells = np.array([list(s) for s in template[::-1]]) == "#"
    if cells.shape != (9, 11) or not cells[3:6, 2:9].all():
        raise ValueError("The aperture must contain its central rectangle")
    edges = set()
    for y, x in zip(*np.nonzero(cells), strict=True):
        q = ((x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1))
        for a, b in zip(q, q[1:] + q[:1], strict=True):
            if (b, a) in edges:
                edges.remove((b, a))
            else:
                edges.add((a, b))
    follow = dict(edges)
    if len(follow) != len(edges):
        raise ValueError("Ambiguous boundary")
    first = min(follow)
    p = [first]
    while (b := follow.pop(p[-1])) != first:
        p.append(b)
    if follow:
        raise ValueError("Hole or disconnected aperture")
    pts = np.array(p)
    d = np.roll(pts, -1, axis=0) - pts
    return pts[np.any(d != np.roll(d, 1, axis=0), axis=1)]


def _ticks(rng: np.random.Generator, n: int, start: int, end: int) -> np.ndarray:
    lengths = rng.uniform(0.73, 1.27, size=n)
    x = np.r_[0.0, lengths.cumsum()]
    return 2 * (x - x[start]) / (x[end] - x[start]) - 1


def coordinates(n: int, q: np.ndarray, half: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Warp each topology by random monotone grid spacings and bevel six outer corners."""
    p = []
    for _ in range(n):
        y = _ticks(rng, 11, 2, 9)
        z = _ticks(rng, 9, 3, 6)
        p.append(np.stack((y[q[:, 0]], z[q[:, 1]]), axis=-1))
    p = np.stack(p)
    verify(p, half)
    p *= half[:, None]
    # Keep each bevel shorter than 13 mm and at most one fourth of either incident edge.
    incoming = np.roll(p, 1, axis=1) - p
    outgoing = np.roll(p, -1, axis=1) - p
    convex = (incoming[..., 1] * outgoing[..., 0] - incoming[..., 0] * outgoing[..., 1]) > 0
    score = np.where(convex, rng.random(convex.shape), -1.0)
    selected = np.argsort(score, axis=1)[:, -6:]
    mask = np.zeros_like(convex)
    mask[np.arange(n)[:, None], selected] = True
    left, right = (np.linalg.norm(v, axis=-1) for v in [incoming, outgoing])
    cut = np.minimum(np.minimum(left, right) * 0.25, rng.uniform(0.008, 0.013, size=mask.shape))
    a = p + incoming * (cut * mask / left)[..., None]
    b = p + outgoing * (cut / right)[..., None]
    both = np.stack((a, b), axis=2)
    keep = np.stack((np.ones_like(mask), mask), axis=2)
    p = both[keep].reshape(n, -1, 2)
    mirror = rng.choice([-1, 1], size=(n, 2))
    p *= mirror[:, None, :]
    reverse = mirror.prod(axis=1) < 0
    p[reverse] = p[reverse, ::-1]
    p[..., 0] += rng.uniform(-0.31, 0.31, (n, 1)) * p[..., 1]
    return p


def check_kernel(vertices: np.ndarray) -> np.ndarray:
    """Find parallel supporting half-planes with inconsistent bounds on any viewpoint.

    A positive gap proves there is no point seeing all of the simple polygon.
    """
    d = np.roll(vertices, -1, axis=1) - vertices
    outward = np.stack((d[..., 1], -d[..., 0]), axis=-1)
    outward /= np.linalg.norm(outward, axis=-1, keepdims=True)
    parallel = (outward @ outward.swapaxes(-2, -1)) < (-1.0 + 1.0e-10)
    bounds = (vertices * outward).sum(-1)
    gap = np.where(parallel, -bounds[:, :, None] - bounds[:, None, :], -np.inf)
    return gap.max(axis=(1, 2))


def gates(n: int = N, seed: int = SEED) -> dict[str, np.ndarray]:
    """Generate fresh starts and a guaranteed geometric witness without filtering trials."""
    if n <= 0 or n % 4:
        raise ValueError("Expected equal numbers per topology")
    rng = np.random.default_rng(seed)
    pos = rng.uniform([-2.0, -0.4, -0.3], [-1.5, 0.4, 0.3], (n, 1, 3))
    vel = rng.uniform([1.8, -0.2, -0.2], [2.2, 0.2, 0.2], (n, 1, 3))
    center = rng.uniform(-0.085, 0.085, (n, 2))
    roll = np.deg2rad(rng.uniform(-55.0, 55.0, n))
    c, s = np.cos(roll), np.sin(roll)
    axes = np.stack((np.stack((c, s), -1), np.stack((-s, c), -1)), 1)
    half = rng.uniform([0.132, 0.058], [0.182, 0.092], (n, 2))
    families = 15 + np.arange(n, dtype=np.int32) % 4
    rng.shuffle(families)
    profiles = [outline(s) for s in _TEMPLATES]
    vertices = np.empty((n, max(map(len, profiles)) + 6, 2), np.float32)
    sizes = np.empty(n, np.int32)
    gap = np.empty(n, np.float32)
    for k, profile in enumerate(profiles, 15):
        sel = families == k
        local = coordinates(int(sel.sum()), profile, half[sel], rng)
        world = center[sel, None, :] + local @ axes[sel]
        gap[sel] = check_kernel(world)
        size = local.shape[1]
        sizes[sel] = size
        vertices[sel, :size] = world
        vertices[sel, size:] = world[:, :1]
    if not (gap > 0.01).all():
        raise ValueError("Insufficient proof of non-star geometry")
    return dict(
        pos=pos.astype(np.float32),
        vel=vel.astype(np.float32),
        quat_xyzw=np.broadcast_to(np.array([0.0, 0.0, 0.0, 1.0], np.float32), (n, 1, 4)),
        thrust=np.zeros((n, 1), np.float32),
        dt=np.float32(0.04),
        sample_id=np.arange(n),
        vertices=vertices,
        nverts=sizes,
        shape_seed=np.int32(seed),
        family=families,
        safe_center=center.astype(np.float32),
        safe_roll=roll.astype(np.float32),
        base_half=half.astype(np.float32),
        kernel_gap=gap,
    )


def preview(scene: dict[str, np.ndarray]) -> str:
    """Draw the first instance of each predefined family at a common metric scale."""
    names = ("单螺旋", "双回折", "交错梳齿", "侧室")
    ids = [int(np.flatnonzero(scene["family"] == k)[0]) for k in range(15, 19)]
    poly = [scene["vertices"][i, : scene["nverts"][i]] for i in ids]
    scale = 204 / max(np.ptp(v, axis=0).max() for v in poly)
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 323">',
        '<rect width="1080" height="323" rx="15" fill="#f5f8fc"/>',
        '<g font-family="sans-serif" fill="#142c46">',
        '<text x="24" y="32" font-size="20" font-weight="bold">独立深凹测试</text>',
        '<text x="1050" y="32" text-anchor="end" font-size="15">'
        "浅蓝为开口　橙色为对准后的机身投影　同一比例</text>",
    ]
    for j, (i, v) in enumerate(zip(ids, poly, strict=True)):
        x = 135 + 270 * j
        shift = (v.min(0) + v.max(0)) * 0.5
        c, s = np.cos(scene["safe_roll"][i]), np.sin(scene["safe_roll"][i])
        shadow = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [0.07, 0.02]
        shadow = shadow @ np.array([[c, s], [-s, c]]) + scene["safe_center"][i]
        for p, fill, stroke in ((v, "#c8e6f1", "#214e70"), (shadow, "#ed9a4c", "#9d4d1e")):
            coords = (p - shift) * [scale, -scale] + [x, 152]
            points = " ".join(f"{a:.2f},{b:.2f}" for a, b in coords)
            svg.append(
                f'<polygon points="{points}" fill="{fill}" stroke="{stroke}" '
                'stroke-width="1.8" stroke-linejoin="round"/>'
            )
        svg.append(f'<text x="{x}" y="281" font-size="18" text-anchor="middle">{names[j]}</text>')
        svg.append(
            f'<text x="{x}" y="304" font-size="14" text-anchor="middle" '
            f'fill="#547086">ID {i} · {len(v)} 个顶点</text>'
        )
    return "\n".join([*svg, "</g></svg>", ""])


def main() -> None:
    """Write the entire unfiltered evaluation cohort."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/osjg/sealed2.npz"))
    parser.add_argument("--svg", type=Path)
    args = parser.parse_args()
    path = args.output
    data = gates()
    path.parent.mkdir(exist_ok=True, parents=True)
    np.savez(path, **data)
    if args.svg:
        args.svg.parent.mkdir(parents=True, exist_ok=True)
        args.svg.write_text(preview(data))
    print(path, np.unique(data["nverts"], return_counts=True), float(data["kernel_gap"].min()))


if __name__ == "__main__":
    main()
