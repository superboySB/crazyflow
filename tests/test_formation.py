"""Task, physics and learning invariants tested without a GPU or upstream runtime."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import yaml

from crazyflow.calibration import load_calibration
from formation import control, imagine, plant, policy, rl, search, task, world


def test_staggered_grid_without_replacement_and_two_independent_throws():
    s = task.scenes(jax.random.key(23), 256)
    assert s.columns.shape == (256, 16, 2)
    pts = np.asarray(s.columns[:, :10])
    assert all(len(np.unique(row, axis=0)) == 10 for row in pts)
    x, y = pts[..., 0], pts[..., 1]
    assert x.min() >= -2.0 and x.max() <= 2.0 and y.min() >= 2 and y.max() < 34
    np.testing.assert_array_equal((4 * x) % 2, (2 * y % 2) == 0)
    assert (
        150 <= s.throws.min()
        and s.throws.max() <= 600
        and jnp.any(s.throws[:, 0] != s.throws[:, 1])
    )
    speeds = jnp.linalg.norm(s.velocity, axis=-1)
    assert 2 <= speeds.min() and speeds.max() <= 5


def test_ball_aims_at_current_team_box_translated_by_mean_velocity():
    s = task.scenes(jax.random.key(223), 16, strength=1.0)
    v = jax.random.normal(jax.random.key(121), s.initial.shape)
    p, u = task.launch(s, s.initial, v)
    t = s.flight[..., None]
    hit = p + t * u - 0.5 * task.GRAVITY * t**2 * jnp.array([0.0, 0.0, 1.0])
    xy = s.initial[..., :2]
    low = xy.min(1, keepdims=True)
    expected = (
        low + (xy.max(1, keepdims=True) - low) * s.picks + t * v.mean(1, keepdims=True)[..., :2]
    )
    np.testing.assert_allclose(hit[..., :2], expected, atol=2e-6)
    np.testing.assert_allclose(
        hit[..., 2], jnp.repeat(s.initial[..., 2].mean(-1, keepdims=True), 2, 1), atol=3e-6
    )
    obj = task.tick_ball(s, task.idle(s), s.initial, v, 0)
    assert not obj.launched.any()
    event = task.tick_ball(s, obj, s.initial, v, s.throws[0, 0])
    assert event.launched[0, 0]
    np.testing.assert_allclose(
        event.pos[0, 0],
        p[0, 0] + task.DT * u[0, 0] - 0.5 * task.GRAVITY * task.DT**2 * jnp.array([0, 0, 1]),
        atol=1e-6,
    )


def test_normalized_laplacian_and_unnormalized_broadcast_match_upstream():
    p = task.slots("triangle")
    n, raw, _, _ = task.geometry((p * 3 + jnp.array([1.0, 5.0, 2.0]))[None], p)
    assert n[0] < 1e-6 and raw[0] > 5
    d = task.pairs(p)
    np.testing.assert_allclose(task.laplacian(d, False), d.sum(-1)[None] - d)
    g = jax.grad(lambda q: task.geometry(q[None], p)[1].sum())(p)
    assert jnp.isfinite(g).all()


def test_sensor_stencil_is_local_and_column_identity_free():
    scene = task.scenes(jax.random.key(1), 4)
    p = scene.initial
    grid = policy.stencil(p, scene.columns)
    assert grid.shape == (4, 3, 9)
    np.testing.assert_array_equal(grid, policy.stencil(p, scene.columns[:, ::-1]))
    nearest = jnp.linalg.norm(scene.columns[:, None] - p[:, :, None, :2], axis=-1).min(-1)
    np.testing.assert_allclose(grid[..., 4], nearest)
    # Without visible projectiles, changing their latent state cannot change actor inputs.
    b = task.idle(scene)
    data = plant.initialize(load_calibration(), p, p * 0, scene.rpy, scene.variation, scene.wind)

    def obs(ball):
        return policy.observe(
            data.states, jnp.zeros((4, 3), int), ball, task.slots("triangle"), scene, 0, "full"
        )[0]

    np.testing.assert_allclose(obs(b), obs(b._replace(pos=p[:, :2] + 1, vel=p[:, :2])))


def test_full_physics_servo_bears_rpm_memory_and_no_inherited_speed_limit():
    tables = load_calibration()
    s = task.scenes(jax.random.key(4), 2)
    data = plant.initialize(tables, s.initial, s.initial * 0, s.rpy, s.variation, s.wind)
    goal = policy.command(data.states.pos, task.slots("triangle"), jnp.zeros((2, 3), int))

    def scan(data):
        return jax.lax.scan(lambda p, _: control.fly(p, goal, tables[0]), data, None, length=100)[0]

    end = jax.jit(scan)(data)
    assert jnp.all(end.core.steps == 1000)
    np.testing.assert_allclose(end.states.vel[..., 1], policy.CRUISE, atol=0.025)
    np.testing.assert_allclose(end.states.pos[..., 2], 1.5, atol=0.025)
    assert jnp.any(jnp.abs(data.states.rotor_vel - end.states.rotor_vel) > 5.0)


def test_gae_masks_terminal_at_shared_first_collision():
    r = jnp.array([1.0, 2.0, 20.0, 40.0])[:, None, None]
    end = jnp.array([0, 1, 0, 1], bool)[:, None]
    v = jnp.zeros_like(r)
    a = rl.advantages(r, v, end, 1.0, 1.0)
    np.testing.assert_allclose(a[:, 0, 0], [3.0, 2.0, 60.0, 40.0])
    assert jnp.isfinite(rl.advantages(r, v, end, 0.95, 0.9)).all()


def test_real_mappo_step_updates_actor_without_fitted_model(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("MAPPO must collect real trajectories only")

    monkeypatch.setattr(world, "transition", fail)
    cfg = yaml.safe_load(Path("config/training.yaml").read_text())
    init, step, _ = rl.create(dict(cfg, batch=8, validation=8, minibatches=2), load_calibration())
    old = init(90)
    new, stats = step(old, jax.random.key(4), 10, 2, 0.2)
    assert all(jnp.isfinite(v) for v in stats.values())
    assert stats["gradient"] > 0 and stats["entropy"] > 0 and stats["critic"] > 0
    for before, after in zip(old[:2], new[:2]):
        assert any((x != y).any() for x, y in zip(jax.tree.leaves(before), jax.tree.leaves(after)))


def test_gumbel_forward_and_gradient():
    key = jax.random.key(131)
    logits = jnp.zeros((7, 3, policy.K))
    noise = jax.random.gumbel(key, logits.shape)
    ids, delta = imagine.straight_through(logits, noise, 0.65)
    np.testing.assert_array_equal(ids, jax.random.categorical(key, logits))
    np.testing.assert_allclose(delta, jnp.asarray(policy.ACTIONS)[ids])
    g = jax.grad(lambda x: imagine.straight_through(x, noise, 0.65)[1].sum())(logits)
    assert jnp.isfinite(g).all() and (g != 0.0).any()


def test_selector_search_rng_and_consistent_control_primitives():
    v = search.candidates(20)
    np.testing.assert_allclose(v.sum(-1), 1.0)
    np.testing.assert_allclose(v[0], [0.28964016, 0.50029711, 0.00007944, 0.2099833], atol=2e-6)
    scene = task.scenes(jax.random.key(9), 2)
    action = jnp.arange(6).reshape(2, 3)
    net, _ = policy.networks(31)
    assert len(net) == 3
    u = policy.command(scene.initial, task.slots("triangle"), action)
    np.testing.assert_allclose(u[..., 1], policy.CRUISE)
    assert jnp.all(u[..., 2] == 1.5)


def test_validation_schedule_and_equivalent_curriculum_lengths():
    for name in ("training", "wide", "ultra"):
        cfg = yaml.safe_load(Path(f"config/{name}.yaml").read_text())
        seq = sorted(rl.validation_steps(cfg))
        assert len(seq) == 25
        assert seq == list(np.ceil(np.linspace(0, cfg["updates"], 25)))
        assert [round(v * cfg["batch"] / 4096) for v in cfg["curriculum"]] == [4, 16]
        assert cfg["batch"] * cfg["updates"] == 983_040


def test_nominal_attitude_pipeline_against_public_crazyflow_sim():
    """Keep the optimized rollout tied to the public simulator's physical transition."""
    from crazyflow.control import Control
    from crazyflow.sim import Sim

    tables = load_calibration()
    s = task.scenes(jax.random.key(4321), 2)
    wind = jax.random.uniform(jax.random.key(658), s.initial.shape, minval=-0.2, maxval=0.2)
    data = plant.initialize(tables, s.initial, s.initial * 0, s.rpy, s.variation, wind)
    sim = Sim(n_worlds=2, n_drones=3, control=Control.attitude, device="cpu")
    sim.data = sim.data.replace(states=data.states)
    forward = jax.jit(lambda state, cmd: plant.advance(state, cmd, tables[0], trace=True))
    commands = jax.random.uniform(jax.random.key(72), (30, 2, 3, 4), minval=-0.08, maxval=0.08)
    commands = commands.at[..., 3].add(tables[0]["mass"] * 9.81)
    for cmd in commands:
        sim.attitude_control(cmd)
        sim.step(10)
        data, samples = forward(data, cmd)
        np.testing.assert_array_equal(samples[-1], data.states.pos)
    for name, atol in (
        ("pos", 1e-5),
        ("vel", 2e-5),
        ("quat", 1e-5),
        ("ang_vel", 2e-4),
        ("rotor_vel", 0.1),
    ):
        a, b = getattr(data.states, name), getattr(sim.data.states, name)
        print(name, float(jnp.abs(a - b).max()))
        np.testing.assert_allclose(a, b, rtol=0, atol=atol)
