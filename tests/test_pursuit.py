"""Pursuit-specific edge cases and an actual closed-loop replay."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from crazyflow.calibration import load_calibration
from pursuit import evaluate, flight, plant, policy, task


def test_layout_and_top_three():
    s = task.scenes(jax.random.key(0), 4)
    assert s.agents.shape == (4, 3, 3)
    np.testing.assert_allclose(s.target[:, 0, :2], task.TARGETS)
    np.testing.assert_array_equal((s.cylinders[..., 0] < 2).sum(1), [4, 5, 6, 6])
    np.testing.assert_array_equal(
        task.blocked(*s[:3]),
        [[True, False, True], [True, True, False], [False, False, True], [True, False, True]],
    )
    visible = task.nearby(s.agents, s.cylinders)
    assert visible.shape == (4, 3, 3, 2)
    assert float(jnp.max(task.norm(visible))) < 2


def test_cylinder_blocks_an_in_range_capture():
    s = task.scenes(jax.random.key(0), 1)
    p = s.agents.at[0, 0].set(jnp.array([0.14, 0.15, 0.5]))
    target = jnp.array([[[-0.14, 0.15, 0.5]]])
    hidden = task.blocked(p, target, s.cylinders)
    scores = task.score(p, jnp.zeros_like(p), target, s.cylinders, hidden)
    assert bool(hidden[0, 0]) and scores.nearest[0] < 0.30 and not scores.capture[0]


def test_prey_normalization_uses_source_axis():
    force = jnp.asarray([[[0.4, 0.0, -3.0]]])
    v = task.evader_velocity(force)
    np.testing.assert_allclose(v, [[[1.3, 0, -1.3]]], atol=4e-5)
    np.testing.assert_allclose(task.norm(task.evader_velocity(force, True)), 1.3, atol=1e-5)


def test_collision_after_capture_is_retained():
    zeros = jnp.zeros((800, 1))
    hit = zeros.at[10].set(1).astype(bool)
    pair = zeros.at[592].set(2)
    results = flight.summary(
        task.Scores(hit, hit, zeros, pair, zeros, zeros.astype(bool), zeros, zeros)
    )
    assert results["success"][0] and results["safe_first"][0] and not results["safe"][0]
    assert int(results["first"][0]) == 11
    assert np.isclose(results["collision"][0], 1 / 800)


def test_random_grid_is_disjoint_from_rounded_reset_cells():
    s = task.scenes(jax.random.key(0), 96)
    s = task.random_cylinders(jax.random.key(21), s)
    active = np.asarray(s.cylinders[..., 0] < 2)
    assert set(active.sum(1)) == {4, 5, 6}
    for i, c in enumerate(np.asarray(s.cylinders)):
        spawn = np.concatenate([s.agents[i], s.target[i]], axis=0)[:, :2]
        grid = np.rint(c[active[i]] / 0.2).astype(int)
        assert (np.sum(grid**2, -1) < 16).all()
        cells = set(map(tuple, grid))
        assert len(cells) == len(grid)
        assert not cells.intersection(map(tuple, np.rint(spawn / 0.2).astype(int)))


def test_speed_cap_only_applies_inside_task():
    s = task.scenes(jax.random.key(1), 1)
    tables = load_calibration()
    v = jnp.zeros_like(s.agents).at[..., 0].set(1.5)
    data = plant.initialize(tables, s.agents, v, *s[3:])
    cmd = jnp.zeros((1, 3, 4)).at[..., 3].set(9.81 * tables[0]["mass"])
    tick = jax.jit(lambda d: plant.advance(d, cmd, tables[0]))
    output = tick(data)
    assert int(output.core.steps[0, 0]) == 5
    assert float(jnp.max(task.norm(output.states.vel))) <= 1.000001
    assert output.states.rotor_vel.shape == (1, 3, 4)


def test_release_nominal_no_collision():
    net, tables, theta = evaluate.load(Path("release/guidance/best.npz"))
    assert theta.shape == (policy.DIM,)
    scene = evaluate.conditions("nominal", 914521, 4)
    run = jax.jit(lambda s: flight.rollout(net, tables, jnp.tile(theta, (4, 1)), s))
    scores = run(scene)
    assert scores.capture.shape == (800, 4)
    assert np.asarray(flight.summary(scores)["safe"]).all()


def test_crazyflow_native_closed_loop():
    """Compare the task's scan to native Sim.step with identical hover starts and commands."""
    from crazyflow import Control, Sim

    s = task.scenes(jax.random.key(0), 1)
    tables = load_calibration()
    data = plant.initialize(tables, s.agents, jnp.zeros_like(s.agents), *s[3:])
    sim = Sim(n_drones=3, control=Control.attitude)
    try:
        sim.data = sim.data.replace(states=data.states)
        tick = jax.jit(lambda d, c: plant.advance(d, c, tables[0]))
        for i in range(5):
            command = jnp.array(
                [
                    [
                        [0.09, -0.10, 0.0, 0.44],
                        [0.02 * i, 0.06, 0.03 * i, 0.42],
                        [-0.04, -0.07, 0.02, 0.445],
                    ]
                ]
            )
            sim.attitude_control(command)
            sim.step(5)
            data = tick(data, command)
            for field in ("pos", "vel", "quat", "ang_vel", "rotor_vel"):
                np.testing.assert_allclose(
                    getattr(data.states, field),
                    getattr(sim.data.states, field),
                    atol=3e-6,
                    rtol=3e-6,
                )
    finally:
        sim.close()
