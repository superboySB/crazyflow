"""Fixed maps cover all levels without changing geometry or entering host maintenance."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from crazyflow.tof.config import EnvConfig
from crazyflow.tof.env import ToFEnv
from crazyflow.tof.scene import Scene, build_scene, nearest_obstacle, raycast


def pool_config(**updates: object) -> EnvConfig:
    """Use a small real geometry bank, retaining the production level layout."""
    return EnvConfig(
        map_mode="fixed_pool",
        map_pool_distances=(1.5, 1.15, 0.85, 0.6, 0.4),
        maps_per_level=2,
        num_maps=10,
        map_size=4.0,
        enable_difficulty_curriculum=False,
        observation_noise=False,
        domain_randomization=False,
        **updates,
    )


def test_generated_pool_has_independent_padded_maps_at_each_density():
    cfg = pool_config()
    scene = build_scene(cfg, jax.devices("cpu")[0])
    np.testing.assert_allclose(scene.obstacle_min_distances, np.repeat(cfg.map_pool_distances, 2))
    assert scene.centers.shape[0] == 10
    assert scene.free_points.shape == (10, 10000, 3)
    assert np.all(np.asarray(scene.free_counts) > 0)
    assert np.all(np.sum(scene.counts, axis=1) <= scene.centers.shape[1])
    assert np.mean(np.sum(scene.counts[-2:], axis=1)) > np.mean(np.sum(scene.counts[:2], axis=1))
    # Two maps at one level must not alias the same obstacle field.
    for start in range(0, 10, 2):
        assert not np.array_equal(scene.centers[start], scene.centers[start + 1])
    duplicate = build_scene(cfg, jax.devices("cpu")[0])
    for name in ("centers", "half_sizes", "kinds", "rotations", "free_points", "free_counts"):
        np.testing.assert_array_equal(getattr(scene, name), getattr(duplicate, name))


def test_queries_route_each_world_to_its_selected_map_only():
    scene = Scene(
        centers=jnp.array([[[1.0, 0.0, 1.0]], [[3.0, 0.0, 1.0]]]),
        half_sizes=jnp.full((2, 1, 3), 0.25),
        kinds=jnp.zeros((2, 1), jnp.int32),
        rotations=jnp.broadcast_to(jnp.eye(3), (2, 1, 3, 3)),
        free_points=jnp.zeros((2, 1, 3)),
        counts=np.array([[1, 0], [1, 0]]),
        room_half_size=10,
        floor=-10,
        ceiling=10,
    )
    ids = jnp.array([1, 0, 1, 0])
    pos = jnp.broadcast_to(jnp.array([0.0, 0.0, 1.0]), (4, 3))
    distance, vector = jax.jit(lambda p, m: nearest_obstacle(scene, p, m))(pos, ids)
    rays = jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0]), (4, 1, 3))
    depth = jax.jit(lambda p, m: raycast(scene, p[:, None], rays, m))(pos, ids)
    np.testing.assert_allclose(distance, [2.75, 0.75, 2.75, 0.75])
    np.testing.assert_allclose(vector[:, 0], distance)
    np.testing.assert_allclose(depth[:, 0], distance)


@pytest.fixture(scope="module")
def pool_environment() -> ToFEnv:
    return ToFEnv(pool_config(), 512, "cpu")


def test_episode_resets_cover_every_level_and_preserve_static_shapes(pool_environment: ToFEnv):
    env = pool_environment
    initial = env.reset(jax.random.PRNGKey(421))
    again = env.reset(jax.random.PRNGKey(422))
    ids = np.asarray(initial.map_id)
    assert set(ids) == set(range(10))
    level_counts = np.bincount(ids // 2, minlength=5)
    assert np.all((level_counts > 65) & (level_counts < 140))
    assert np.mean(ids != np.asarray(again.map_id)) > 0.75
    assert initial.obs.shape == (512, 344)
    assert initial.critic_obs.shape == (512, 434)
    distances, _ = nearest_obstacle(env.scene, initial.sim.states.pos[:, 0], initial.map_id)
    assert np.all(np.asarray(distances) >= env.cfg.spawn_clearance - 1e-6)
    # Geometry remains one compact bank; reset does not replicate/mutate it.
    before = env.scene
    env.reset(jax.random.PRNGKey(423)).obs.block_until_ready()
    assert env.scene is before


def test_fixed_pool_never_reads_device_counters_or_regenerates(pool_environment: ToFEnv):
    class DeviceCounter:
        def __int__(self) -> int:
            raise AssertionError("fixed maps must not synchronize a device counter")

    class State:
        map_reset_batches = DeviceCounter()

    env = pool_environment
    state = State()
    scene, reset, step, cfg = env.scene, env.reset, env.step, env.cfg
    for _ in range(5):
        following, changed = env.maybe_regenerate(state)
        assert following is state and not changed
    assert env.scene is scene and env.reset is reset and env.step is step
    assert env.cfg == cfg
    assert env.runtime_state()["generation"] == 0
    assert env.runtime_state()["map_changes"] == []
    assert not dataclasses.replace(cfg, map_mode="legacy").enable_difficulty_curriculum
