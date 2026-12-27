"""Differential tests against the pinned FormationUnified PyTorch reward and event labels."""

import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from formation import task


@pytest.mark.parametrize("evaluation", [False, True])
def test_formation_unified(evaluation):
    with np.load(os.getenv("CF_REFERENCE", "tests/reference.npz"), allow_pickle=False) as f:
        arr = {name: jnp.asarray(x) for name, x in f.items()}
    n = len(arr["pos"])
    scene = task.scenes(jax.random.key(1), n)._replace(columns=arr["columns"])
    ball = task.Ball(arr["ball"], arr["velocity"], arr["launched"])
    previous = arr[f"previous_{evaluation}"]

    def call():
        return task.measure(
            scene,
            ball,
            arr["pos"],
            arr["vel"],
            arr["head"],
            arr["yaw"],
            arr["effort"],
            arr["throttle"],
            arr["action"],
            task.slots("triangle"),
            arr["progress"],
            previous,
            evaluation,
        )

    m = jax.jit(call)()
    error = jnp.abs(m.terms - arr[f"terms_{evaluation}"])
    re = m.terms @ jnp.array(task.WEIGHTS)
    diff = jnp.abs(re - arr[f"reward_{evaluation}"])
    print(evaluation, "component max", error.max((0, 1)), "reward max", diff.max())
    np.testing.assert_allclose(m.normalized, arr["norm"], atol=2e-6)
    np.testing.assert_allclose(m.raw, arr["raw"], atol=2e-6)
    np.testing.assert_array_equal(m.unsafe, arr["flags"])
    np.testing.assert_allclose(m.terms, arr[f"terms_{evaluation}"], atol=4e-5)
    np.testing.assert_allclose(re, arr[f"reward_{evaluation}"], atol=2e-5)
    timeout = arr["progress"] >= task.STEPS
    intact = ~(previous | m.unsafe.any(-1)) if evaluation else timeout
    done = timeout if evaluation else timeout | m.unsafe.any(-1)
    success = intact & (m.raw < 5) & (arr["pos"][..., 1] > 40).all(-1) & (m.change.mean(-1) < 0.005)
    np.testing.assert_array_equal(done, arr[f"done_{evaluation}"])
    np.testing.assert_array_equal(intact, arr[f"intact_{evaluation}"])
    np.testing.assert_array_equal(success, arr[f"success_{evaluation}"])


def test_source_grid_ranges_and_launch():
    from formation import policy

    with np.load(os.getenv("CF_REFERENCE", "tests/reference.npz"), allow_pickle=False) as f:
        d = {k: jnp.asarray(v) for k, v in f.items()}
    np.testing.assert_array_equal(task.grid_positions(d["grid_indices"]), d["grid_pos"])
    ranges = policy.stencil(d["pos"], d["columns"])
    np.testing.assert_allclose(ranges, d["ranges"], atol=5e-6)
    speed = 2.0 + 3.0 * d["draw_speed"]
    direction = 2.0 * d["draw_direction"] - 1.0
    scene = task.scenes(jax.random.key(12), len(ranges))._replace(
        velocity=speed * direction / jnp.linalg.norm(direction, axis=-1, keepdims=True),
        heights=d["draw_height"] + 0.5,
        flight=0.8 * d["draw_duration"] + 0.8,
        picks=d["draw_picks"],
    )
    pos, vel = task.launch(scene, d["pos"], d["vel"])
    print(
        "max range",
        abs(ranges - d["ranges"]).max(),
        "position",
        abs(pos - d["launch_pos"]).max(),
        "velocity",
        abs(vel - d["launch_vel"]).max(),
    )
    np.testing.assert_allclose(pos, d["launch_pos"], atol=1.6e-5)
    np.testing.assert_allclose(vel, d["launch_vel"], atol=2e-6)
