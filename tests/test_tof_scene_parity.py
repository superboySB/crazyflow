"""Task geometry compatibility and conservative reference-body collision checks."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from crazyflow.tof.config import EnvConfig
from crazyflow.tof.env import ToFEnv
from crazyflow.tof.scene import (
    Scene,
    body_support_collision,
    build_scene,
    nearest_obstacle,
    raycast,
)


def scene_with(centers: list[list[float]], sizes: list[list[float]], kinds: list[int]) -> Scene:
    """Create one map with distant boundaries and unrotated obstacle primitives."""
    count = len(centers)
    return Scene(
        centers=jnp.asarray([centers]),
        half_sizes=jnp.asarray([sizes]),
        kinds=jnp.asarray([kinds]),
        rotations=jnp.broadcast_to(jnp.eye(3), (1, count, 3, 3)),
        free_points=jnp.zeros((1, 1, 3)),
        counts=np.array([[count, 0]]),
        floor=0.0,
        ceiling=10.0,
        room_half_size=10.0,
    )


def test_old_config_defaults_and_new_variants_roundtrip():
    old = EnvConfig(**{"num_maps": 1})
    assert old.geometry_variant == "legacy"
    assert old.collision_shape == "sphere"
    current = dataclasses.replace(old, geometry_variant="crazyrl", collision_shape="body_support")
    assert EnvConfig(**current.to_dict()) == current
    for field in ("geometry_variant", "collision_shape"):
        with pytest.raises(ValueError, match=field):
            EnvConfig(**{field: "unknown"})


def test_generated_reference_anchors_preserve_sizes_rotations_and_legacy_layout():
    cfg = EnvConfig(num_maps=1)
    legacy = build_scene(cfg, jax.devices("cpu")[0])
    current = build_scene(
        dataclasses.replace(cfg, geometry_variant="crazyrl"), jax.devices("cpu")[0]
    )
    np.testing.assert_array_equal(current.counts, legacy.counts)
    np.testing.assert_array_equal(current.half_sizes, legacy.half_sizes)
    np.testing.assert_array_equal(current.rotations, legacy.rotations)
    np.testing.assert_array_equal(current.kinds, legacy.kinds)
    columns, floaters = np.asarray(legacy.counts[0])
    active = columns + floaters
    centers = np.asarray(legacy.centers[0, :active])
    expected = centers.copy()
    expected[:columns, 2] += 0.05
    cones = np.flatnonzero(np.asarray(legacy.kinds[0, columns:active]) == 2) + columns
    assert len(cones) > 0
    expected[cones] += (
        np.asarray(legacy.rotations[0, cones, :, 2])
        * np.asarray(legacy.half_sizes[0, cones, 2])[:, None]
    )
    np.testing.assert_allclose(current.centers[0, :active], expected, atol=2e-6)
    np.testing.assert_allclose(legacy.centers[0, :columns, 2], legacy.half_sizes[0, :columns, 2])
    np.testing.assert_allclose(
        current.centers[0, :columns, 2] - current.half_sizes[0, :columns, 2], 0.05, atol=2e-7
    )


def test_shifted_rotated_cone_has_reference_anchor_as_base_center():
    rotation = Rotation.from_euler("y", 90, degrees=True).as_matrix()
    anchor = np.array([0.0, 0.0, 2.0])
    half_height = 0.3
    center = anchor + rotation[:, 2] * half_height
    scene = scene_with([center.tolist()], [[0.3, 0.3, half_height]], [2])
    scene.rotations = jnp.asarray(rotation)[None, None]
    # Cast along the cone axis from below its base: the base remains at anchor.
    origin = jnp.asarray(anchor - rotation[:, 2] * 0.2)[None, None]
    direction = jnp.asarray(rotation[:, 2])[None, None]
    np.testing.assert_allclose(
        raycast(scene, origin, direction, jnp.array([0])), [[0.2]], atol=1e-6
    )


def test_body_support_boundary_planes_follow_full_body_attitude():
    scene = scene_with([[1000.0, 1000.0, 1000.0]], [[0.1, 0.1, 0.1]], [0])
    pos = jnp.array(
        [
            [0.0, 0.0, 0.03],
            [0.0, 0.0, 0.03],
            [0.0, 0.0, 9.97],
            [0.0, 0.0, 9.97],
            [9.91, 0.0, 1.0],
            [9.91, 0.0, 1.0],
            [-9.94, 0.0, 1.0],
            [0.0, 9.94, 1.0],
            [0.0, -9.94, 1.0],
            [0.0, 0.0, -0.01],
        ]
    )
    matrices = Rotation.from_euler(
        "xyz",
        [[0, 0, 0], [0, 90, 0], [0, 0, 0], [90, 0, 0], [0, 0, 0], [0, 0, 45]] + [[0, 0, 0]] * 4,
        degrees=True,
    ).as_matrix()
    result = jax.jit(
        lambda p, r: body_support_collision(scene, p, r, jnp.zeros(len(p), jnp.int32))
    )(pos, jnp.asarray(matrices))
    np.testing.assert_array_equal(
        result, [False, True, False, True, False, True, True, True, True, True]
    )


@pytest.mark.parametrize("kind,near,far", [(0, 1.06, 1.08), (1, 1.06, 1.08), (2, 0.56, 0.60)])
def test_body_support_simple_box_cylinder_and_cone_cases(kind: int, near: float, far: float):
    scene = scene_with([[0.0, 0.0, 2.0]], [[1.0, 1.0, 1.0]], [kind])
    pos = jnp.array([[near, 0.0, 2.0], [far, 0.0, 2.0], [0.0, 0.0, 2.0]])
    result = body_support_collision(
        scene, pos, jnp.tile(jnp.eye(3), (3, 1, 1)), jnp.zeros(3, jnp.int32)
    )
    np.testing.assert_array_equal(result, [True, False, True])


def test_body_support_checks_farther_obstacles_with_different_surface_normals():
    scene = scene_with([[0.0, 0.0, 1.14], [0.17, 0.0, 1.0]], [[0.1] * 3] * 2, [0, 0])
    pos = jnp.array([[0.0, 0.0, 1.0]])
    distance, vector = nearest_obstacle(scene, pos, jnp.array([0]))
    np.testing.assert_allclose(distance, [0.04], atol=1e-6)
    np.testing.assert_allclose(vector, [[0.0, 0.0, 0.04]], atol=1e-6)
    # The nearest obstacle is above and clear of the .0225m body height. The
    # farther obstacle's .07m x clearance intersects the .075m body half-width.
    assert bool(body_support_collision(scene, pos, jnp.eye(3)[None], jnp.array([0]))[0])


def test_body_support_physics_still_stops_simulator_gradients():
    env = ToFEnv(
        EnvConfig(
            num_maps=1,
            geometry_variant="crazyrl",
            collision_shape="body_support",
            observation_noise=False,
            domain_randomization=False,
        ),
        1,
        "cpu",
    )
    state = env.reset(jax.random.PRNGKey(4))
    gradient = jax.grad(lambda a: jnp.sum(env.step(state, a)[0].sim.states.pos))(jnp.zeros((1, 4)))
    np.testing.assert_array_equal(gradient, 0)
