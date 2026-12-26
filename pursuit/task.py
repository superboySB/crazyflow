"""HideAndSeek at thu-uav/Multi-UAV-pursuit-evasion c1041e8, MIT (see docs/THU-LICENSE).

Layout arrays are in metres. Shapes are [B,3,3] for pursuers, [B,1,3]
for the prey and [B,6,2] for cylinders with inactive entries at x=20.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

SCENES = ("wall", "narrow_gap", "random", "passage")
AGENTS = (
    ((0.6, 0.4), (0.6, 0), (0.6, -0.4)),
    ((0, 0.7), (0.2, 0.7), (-0.2, 0.7)),
    ((0.6, 0), (0.8, 0), (0.8, -0.2)),
    ((0.6, 0), (0.8, 0.2), (0.8, -0.2)),
)
TARGETS = ((-0.8, 0), (-0.5, 0.2), (-0.8, 0), (0, 0.6))
CYLINDERS = (
    ((0, 0.15), (0, -0.15), (0, 0.45), (0, -0.45), (20, 0), (20, 0)),
    ((0.3, -0.3), (0.3, 0.3), (-0.3, 0.3), (-0.3, -0.3), (0, 0.3), (20, 0)),
    ((0.6, 0.4), (-0.6, 0.4), (-0.2, 0.4), (0, 0.2), (-0.2, -0.4), (0, -0.2)),
    ((0, 0.3), (-0.2, 0.3), (0.2, 0.3), (0.2, -0.2), (-0.2, -0.2), (0, -0.2)),
)
DT = 0.01
STEPS = 800
EPS = 1e-5


class Scene(NamedTuple):
    agents: jax.Array
    target: jax.Array
    cylinders: jax.Array
    rpy: jax.Array
    variation: jax.Array
    wind: jax.Array


def scenes(key, count, amplitude=0.0, rotate=False):
    """Keep official resets at zero amplitude. Replicates are interleaved by scene."""
    idx = jnp.arange(count) % 4
    keys = jax.random.split(key, 8)
    angle = jax.random.uniform(keys[0], (count,), minval=-jnp.pi, maxval=jnp.pi) * float(rotate)
    x, y = jnp.cos(angle), jnp.sin(angle)
    rot = jnp.stack([x, y, -y, x], -1).reshape(-1, 2, 2)

    def noise(i, n, scale):
        return (
            amplitude
            * jax.random.uniform(keys[i], (count, n, 3), minval=-1, maxval=1)
            * jnp.asarray(scale)
        )

    def start(xy, i):
        n = xy.shape[1]
        return jnp.concatenate([xy @ rot, jnp.full((count, n, 1), 0.5)], -1) + noise(
            i, n, [0.015, 0.015, 0.035]
        )

    cylinders = jnp.asarray(CYLINDERS)[idx]
    cylinders = jnp.where(cylinders[..., 0:1] < 2, cylinders @ rot, cylinders)
    return Scene(
        start(jnp.asarray(AGENTS)[idx], 1),
        start(jnp.asarray(TARGETS)[idx, None], 2),
        cylinders,
        noise(3, 3, [0.035, 0.035, 0.08]),
        1 + noise(4, 3, [0.03, 0.03, 0.08]),
        noise(5, 3, 0.15),
    )


def norm(x):
    return jnp.sqrt(jnp.sum(x * x, -1))


def blocked(pos, prey, cyl):
    """Exactly the upstream perpendicular foot and line-distance tests in XY."""
    d = (prey - pos)[..., None, :2]
    a = cyl[:, None] - pos[:, :, None, :2]
    t = jnp.sum(a * d, -1) / (jnp.sum(d * d, -1) + EPS)
    c = cyl[:, None] - prey[:, :, None, :2]
    dist = jnp.abs(d[..., 0] * c[..., 1] - d[..., 1] * c[..., 0]) / (norm(d) + EPS)
    return jnp.any((t >= 0) & (t <= 1) & (dist <= 0.1) & (cyl[:, None, :, 0] < 2), -1)


def evader_force(pos, prey, cyl, occluded):
    """Upstream pursuer, circular wall, vertical slab and cylinder forces."""
    rel = prey - pos
    d = norm(rel)
    repulsion = jnp.sum(
        rel * ((d < 100) & ~occluded)[..., None] / (d[..., None] + EPS) ** 2, 1, keepdims=True
    )
    xy = prey[..., :2]
    r = norm(xy)
    inward = (
        -xy
        / (r[..., None] + EPS)
        / jnp.where(jnp.sum(xy**2, -1) > 0.9**2, EPS, 0.9 - r + EPS)[..., None]
    )
    z = prey[..., 2:3]
    top = jnp.where(z > 1.2, -1 / EPS, -(1.2 - z) / ((1.2 - z) ** 2 + EPS))
    bottom = jnp.where(z < 0, 1 / EPS, z / (z * z + EPS))
    offset = xy - cyl
    distance = norm(offset)[..., None]
    obstacles = offset / (distance + EPS) / (distance - 0.1 + EPS)
    close = jnp.where((cyl[..., 0:1] < 2) & (distance < 100), obstacles, 0).sum(1, keepdims=True)
    return (
        repulsion
        + jnp.concatenate([inward, top + bottom], -1)
        + jnp.pad(close, ((0, 0), (0, 0), (0, 1)))
    )


def evader_velocity(force, vector=False):
    # _pre_sim_step uses dim=1 for a [world,1,3] force. Keep component-wise
    # normalization in the benchmark, report Euclidean normalization separately.
    direction = jnp.linalg.norm(force, axis=-1 if vector else 1, keepdims=True)
    return 1.3 * force / (direction + EPS)


def nearby(pos, cyl):
    """Three nearest observed cylinders, ignoring the inactive underground slots."""
    rel = cyl[:, None] - pos[:, :, None, :2]
    _, idx = jax.lax.top_k(-jnp.sum(rel * rel, -1), 3)
    return jnp.take_along_axis(rel, idx[..., None], axis=2)


class Scores(NamedTuple):
    capture: jax.Array
    visible: jax.Array
    cylinder: jax.Array
    pair: jax.Array
    wall: jax.Array
    ground: jax.Array
    nearest: jax.Array
    reward: jax.Array


def score(pos, vel, prey, cyl, occluded):
    """HideAndSeek reward and team events sampled after each task tick."""
    d = norm(prey - pos)
    capture = jnp.any((d < 0.3) & ~occluded, 1)
    visible = jnp.any(~occluded, 1)
    cylinder = jnp.sum(norm(nearby(pos, cyl)) - 0.1 < 0.07, -1)
    pair_dist = norm(pos[:, :, None] - pos[:, None])
    pair = jnp.sum((pair_dist < 0.14) & ~jnp.eye(3, dtype=bool), -1)
    wall = (pos[..., 2] > 1.2).astype(float) + (jnp.sum(pos[..., :2] ** 2, -1) > 0.9**2)
    ground = jnp.any(pos[..., 2] <= 0, 1)
    cost = d * (d > 0.3) + 100 * (cylinder + pair + wall) + 10 * (norm(vel) > 1.0)
    return Scores(
        capture,
        visible,
        cylinder.sum(1),
        pair.sum(1),
        wall.sum(1),
        ground,
        d.min(1),
        60 * capture - cost.mean(1),
    )


def random_cylinders(key, scene):
    """HideAndSeek.rejection_sampling_random_cylinder on its 9 x 9 grid."""
    coords = jnp.array([(x, y) for x in range(-4, 5) for y in range(-4, 5) if x * x + y * y < 16])
    init = jnp.concatenate((scene.agents, scene.target), axis=1)[..., :2]
    taken = jnp.rint(init / 0.2)[:, :, None, :]
    occupied = jnp.any(jnp.all(taken == coords, axis=-1), axis=1)
    a, b = jax.random.split(key)
    _, idx = jax.lax.top_k(jax.random.uniform(a, occupied.shape) - 2 * occupied, 6)
    count = jax.random.randint(b, (init.shape[0], 1), 4, 7)
    cyl = jnp.where((jnp.arange(6) < count)[..., None], coords[idx] * 0.2, jnp.array([20.0, 0.0]))
    return scene._replace(cylinders=cyl)
