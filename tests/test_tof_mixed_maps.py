"""Spatially mixed fixed maps retain separation and device-only density lookup."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from crazyflow.tof.config import EnvConfig
from crazyflow.tof.scene import Scene, _density_at_numpy, build_scene, density_levels


def config(**updates: object) -> EnvConfig:
    base = EnvConfig(
        map_mode="fixed_pool",
        map_layout="mixed",
        map_density_grid=2,
        map_pool_distances=(1.5, 0.8, 0.4),
        maps_per_level=1,
        num_maps=3,
        map_size=6,
        enable_difficulty_curriculum=False,
    )
    return replace(base, **updates)


@pytest.mark.parametrize(
    "changes", [{"map_mode": "legacy"}, {"map_density_grid": 1}, {"map_layout": "invalid"}]
)
def test_invalid_mixed_layout_rejected(changes: dict[str, object]):
    with pytest.raises(ValueError):
        config(**changes)


def test_every_map_contains_every_density_and_preserves_column_separation():
    cfg = config()
    scene = build_scene(cfg, jax.devices("cpu")[0])
    again = build_scene(cfg, jax.devices("cpu")[0])
    for name in ("centers", "half_sizes", "density_grid", "free_points", "free_counts"):
        np.testing.assert_array_equal(getattr(scene, name), getattr(again, name))
    grids = np.asarray(scene.density_grid)
    assert grids.shape == (3, 2, 2)
    assert not np.array_equal(grids[0], grids[1])
    assert np.all(np.asarray(scene.free_counts) > 0)
    for mi, grid in enumerate(grids):
        np.testing.assert_allclose(np.unique(grid), sorted(cfg.map_pool_distances))
        xy = np.asarray(scene.centers)[mi, : scene.counts[mi, 0], :2]
        radii = cfg.obstacle_size_max + _density_at_numpy(xy, grid, cfg.map_size)
        pairs = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
        pairs += np.eye(len(xy)) * 100
        assert np.all(pairs + 1e-6 >= np.maximum(radii[:, None], radii[None]))
    assert scene.centers.shape[1] >= np.max(scene.counts.sum(axis=1))
    assert cfg == EnvConfig(**cfg.to_dict())


def test_density_lookup_uses_each_map_and_explicit_map_extent_under_jit():
    grids = jnp.array([[[1.5, 0.8], [0.4, 1.5]], [[0.4, 1.5], [0.8, 0.4]]])
    scene = Scene(
        jnp.zeros((2, 1, 3)),
        jnp.ones((2, 1, 3)),
        jnp.zeros((2, 1), int),
        jnp.broadcast_to(jnp.eye(3), (2, 1, 3, 3)),
        jnp.zeros((2, 1, 3)),
        np.ones((2, 2), int),
        density_grid=grids,
        map_size=8,
    )
    pos = jnp.array([[-3, -3, 1], [-3, 3, 1], [3, -3, 1], [3, 3, 1], [-100, -100, 1]])
    ids = jnp.array([0, 0, 0, 1, 1])
    indices = jax.jit(lambda m, p: density_levels(scene, m, p, (1.5, 0.8, 0.4)))(ids, pos)
    np.testing.assert_array_equal(indices, [0, 1, 2, 2, 2])
