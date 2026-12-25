"""Closed-loop contracts for the Crazyflow camera drone."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from cinema import amp, flight, policy, priors, scenes, train
from cinema import physics as ph
from crazyflow.paths import resource_path


def hover(batch: int = 1) -> tuple[jax.Array, jax.Array, jax.Array]:
    x = jnp.zeros((batch, 17)).at[:, 2].set(1.5).at[:, 6].set(1)
    x = x.at[:, 13:].set(ph.rpm(ph.MASS * 9.81 / 4))
    return x, jnp.tile(ph.HOVER, (batch, 1)), jnp.tile(jnp.array([1.0, 0.0, 0.0, 0.0]), (batch, 1))


def test_hover_and_motor_lag_at_150hz() -> None:
    x, u, d = hover(2)
    y, ticks = ph.step(x, u.at[1, 0].add(4.0), d)
    assert ph.DT == 1 / 50 and ph.H == 1 / 150 and ticks.shape == (3, 2, 17)
    np.testing.assert_allclose(y[0], x[0], atol=1e-5, rtol=2e-6)
    np.testing.assert_array_equal(y, ticks[-1])
    # At tick 1 the new command already spins up the rotors, but the old RPM
    # determines the thrust. A direct-acceleration surrogate fails this check.
    np.testing.assert_allclose(ticks[0, 1, :13], ticks[0, 0, :13], atol=1e-6)
    assert jnp.all(ticks[0, 1, 13:] > x[1, 13:])
    assert ticks[1, 1, 9] > 0 and y[1, 2] > x[1, 2]


def test_drag_gravity_wind_and_tilt_match_body_frame_equations() -> None:
    x, u, _ = hover()
    rot = Rotation.from_euler("xyz", [0.31, -0.58, 1.82])
    v = np.array([2.0, -0.8, 0.2])
    x = x.at[0, 3:7].set(rot.as_quat()).at[0, 7:10].set(v)
    domain = jnp.array([[0.93, 0.29, -0.51, 0.38]])
    y = ph.tick(x, u, domain)
    body_drag = np.asarray(ph.P["drag_matrix"]) @ rot.inv().apply(v)
    a = rot.apply(body_drag / ph.MASS + [0, 0, 9.81 * 0.93]) - [0, 0, 9.81] + domain[0, 1:]
    np.testing.assert_allclose((y[0, 7:10] - v) / ph.H, a, atol=3e-5)
    np.testing.assert_allclose(y[0, :3], x[0, :3] + ph.H * y[0, 7:10], atol=2e-7)


def test_mixer_saturation_and_quaternion_kinematics() -> None:
    x, _, _ = hover(4)
    u = jnp.stack((ph.LOW, ph.HIGH, ph.LOW.at[1:].set(ph.HIGH[1:]), ph.HOVER))
    rpm = ph.controller(x, u)
    thrust = ph.K0 + rpm * (ph.K1 + ph.K2 * rpm)
    assert jnp.all((thrust >= ph.MIN_N - 1e-6) & (thrust <= ph.MAX_N + 1e-6))
    np.testing.assert_allclose(thrust[-1], 9.81 * ph.MASS / 4, rtol=1e-6)
    rotation = Rotation.from_euler("xyz", [0.5, 0.7, 0.9])
    q = jnp.asarray(rotation.as_quat())
    dr = jnp.array([0.1, -0.08, -0.01])
    expected = (rotation * Rotation.from_rotvec(np.asarray(dr))).as_quat()
    np.testing.assert_allclose(ph.integrate(q, dr), expected, atol=2e-7)
    assert jnp.isfinite(jax.jacrev(ph.integrate, argnums=1)(q, jnp.zeros(3))).all()


def test_solved_bank_replays_from_initial_states_and_actions() -> None:
    with np.load(resource_path("assets/models/loops.npz"), allow_pickle=False) as bank:
        x, u = bank["x"], bank["u"]
    assert x.shape == (101, 12, 17) and u.shape == (100, 12, 4)
    assert np.all((u >= np.asarray(ph.LOW)) & (u <= np.asarray(ph.HIGH)))
    _, _, d = hover(x.shape[1])

    def advance(state, command):
        y, _ = ph.step(state, command, d)
        return y, y

    _, replay = jax.lax.scan(advance, x[0], u)
    np.testing.assert_allclose(replay[:, :, :13], x[1:, :, :13], atol=2e-4)
    np.testing.assert_allclose(replay[:, :, 13:], x[1:, :, 13:], atol=1.0)
    np.testing.assert_allclose(jnp.linalg.norm(replay[:, :, 3:7], axis=-1), 1.0, atol=2e-6)


def test_training_windows_omit_held_out_loop_sizes() -> None:
    bank = train.load_bank(resource_path("assets/models/loops.npz"))
    # Tag each bank column in position x. Procedural shots always start at x=0.
    columns = 100 + jnp.arange(bank.shape[1])
    bank = bank.at[:, :, 0].set(columns)
    refs, initial, _ = train.samples(jax.random.key(27), bank, 256, 8, 0.0)
    np.testing.assert_allclose(initial[:, 0], refs[0, :, 0])
    assert set(np.asarray(refs[0, :, 0])) == {0, 100, 101, 103, 104, 106, 107, 109, 110}


def test_observation_uses_relative_heading_and_no_simulator_rpm() -> None:
    x, prev, _ = hover()
    ref = jnp.concatenate((x[:, :13], ph.HOVER[None]), axis=1)
    ref = (
        ref.at[0, :3].add(jnp.array([0.3, -0.1, -0.2])).at[0, 7:10].set(jnp.array([1.0, 2.0, 3.0]))
    )
    prev = prev + jnp.array([1.0, -1.0, 0.5, 0.2])
    obs = policy.observe(x, prev, ref)
    assert obs.shape == (1, 32)
    np.testing.assert_allclose(obs[:, 22:26], (prev - ph.HOVER) / policy.SCALE)
    yaw = Rotation.from_euler("z", 2.1)

    def transform(state):
        state = np.array(state)
        state[:, :3] = yaw.apply(state[:, :3]) + [2.0, 3.0, 4.0]
        state[:, 3:7] = (yaw * Rotation.from_quat(state[:, 3:7])).as_quat()
        state[:, 7:10] = yaw.apply(state[:, 7:10])
        return jnp.asarray(state)

    alt = transform(x).at[:, 13:].set(0.0).at[:, 3:7].multiply(-1)
    np.testing.assert_allclose(policy.observe(alt, prev, transform(ref)), obs, atol=1e-6)


def test_camera_history_and_deployed_policy_round_trip(tmp_path: Path) -> None:
    x, u, _ = hover()
    q = Rotation.from_euler("z", np.pi / 2).as_quat()
    x = x.at[0, 3:7].set(q)
    rel = jnp.array([[0.0, 2.0, 0.0]])
    old = rel * np.exp(ph.DT)
    np.testing.assert_allclose(
        policy.camera(x, rel, old), [[1.0, 0.0, 0.0, -np.log(2), 0.25]], atol=2e-6
    )
    assert policy.camera(x, rel, rel)[0, 4] == 0.0
    assert jnp.isfinite(policy.camera(x, rel * 0, old)).all()
    p = policy.init(jax.random.key(4), width=8)
    p["w1"] = jnp.pad(p["w1"], ((0, 5), (0, 0)), constant_values=0.1)
    ref = jnp.concatenate((x[:, :13], u), axis=1)
    with pytest.raises(ValueError):
        policy.act(p, x, u, ref)
    out = tmp_path / "policy.npz"
    policy.save(out, p, step=10)
    with np.load(out, allow_pickle=False) as package:
        assert "predictor" not in package and package["meta_step"] == 10
    loaded = policy.load(out)
    action = policy.act(loaded, x, u, ref, rel, old)
    np.testing.assert_allclose(action, policy.act(p, x, u, ref, rel, old))
    assert jnp.all((action >= ph.LOW) & (action <= ph.HIGH))


def test_no_lookahead_with_fixed_map(monkeypatch: pytest.MonkeyPatch) -> None:
    """Alter future subject measurements, checking both planner and policy outputs."""
    cutoff = 10
    target_fn = scenes.subject_curve

    def change_future(*args, **kwargs):
        target = target_fn(*args, **kwargs)
        target[cutoff:] += [1.0, 0.1, 0.3]
        return target

    # Scene generation reserves a corridor around the subject. Use an
    # identical map in both runs to isolate causality in the live planner.
    fixed_map = scenes.batch("track", 42, 1, 0.4, count=5).obstacles[0]
    monkeypatch.setattr(scenes, "pillars", lambda rng, target, count: fixed_map)
    s = scenes.batch("track", 42, 1, 0.4, count=5)
    monkeypatch.setattr(scenes, "subject_curve", change_future)
    changed = scenes.batch("track", 42, 1, 0.4, count=5)
    assert not np.array_equal(changed.target[cutoff:], s.target[cutoff:])
    np.testing.assert_allclose(s.ref[:cutoff], changed.ref[:cutoff], atol=1e-6)
    params = policy.init(jax.random.key(17), width=8)
    params["w1"] = jnp.pad(params["w1"], ((0, 5), (0, 0)), constant_values=0.12)
    x, u, gap = flight.fly(params, s)
    xx, uu, _ = flight.fly(params, changed)
    np.testing.assert_array_equal(u[:cutoff], uu[:cutoff])
    np.testing.assert_array_equal(x[: cutoff + 1], xx[: cutoff + 1])
    assert not np.array_equal(u[cutoff:], uu[cutoff:])
    assert x.shape == (21, 1, 17) and u.shape == (21, 1, 4) and gap.shape == (21, 1)


def test_subject_contact_is_checked_inside_the_control_interval() -> None:
    x, cmd, d = hover()
    a = x[:, :3] - jnp.array([0.4, 0, 0])
    b = x[:, :3] + jnp.array([0.4, 0, 0])
    obstacles = jnp.empty((1, 0, 3))
    y, gap = flight.advance(x, cmd, d, a, b, obstacles)
    assert flight.clearance(x[:, :3], a, obstacles)[0] > 0
    assert flight.clearance(y[:, :3], b, obstacles)[0] > 0
    assert gap[0] < 0


def test_bptt_gradient_and_detached_auxiliary_target() -> None:
    bank = train.load_bank(resource_path("assets/models/loops.npz"))
    p = policy.init(jax.random.key(5), width=16)

    def loss(params, target, aux):
        return train.loss(params, target, jax.random.key(17), bank, 4, 8, 1.0, aux)

    gradient = jax.jit(jax.value_and_grad(loss, argnums=(0, 1), has_aux=True), static_argnums=2)
    (base, _), (g, _) = gradient(p, p, 0.0)
    assert all(jnp.isfinite(v).all() for v in g.values())
    assert jnp.linalg.norm(g["w1"]) > 0
    np.testing.assert_array_equal(g["predictor"], 0.0)
    (value, stats), (gp, target_grad) = gradient(p, p, 0.1)
    np.testing.assert_allclose(value - base, 0.1 * stats[-1], atol=2e-6)
    assert jnp.linalg.norm(gp["predictor"]) > 0
    assert all(not jnp.any(v) for v in target_grad.values())

    # Compare the full physics gradient to a central difference on the output bias.
    f = jax.jit(lambda bias: loss(dict(p, b3=bias), p, 0.0)[0])
    eps = 0.01
    shift = jnp.array([eps, 0.0, 0.0, 0.0])
    slope = (f(p["b3"] + shift) - f(p["b3"] - shift)) / (2 * eps)
    np.testing.assert_allclose(slope, g["b3"][0], atol=3e-4, rtol=0.02)


def test_amp_demo_and_simulator_use_same_transition_layout() -> None:
    t = np.arange(6) * ph.DT
    v = np.array([0.3, -0.9, 0.2])
    pos = t[:, None] * v
    q = Rotation.from_euler("z", 0.4 + t[:, None] * 0.7).as_quat()
    target = pos * 2 + [1.0, 0.0, 0.1]
    demo = priors.Motion(t, pos, q, target, {})
    expected = priors.transitions(demo, yaw_copies=1)
    x = np.column_stack(
        (pos, q, np.tile(v, (6, 1)), np.tile([0, 0, 0.7], (6, 1)), np.zeros((6, 4)))
    )
    history = (target - pos)[np.maximum(0, np.arange(6)[:, None] - np.arange(4))]
    simulated = amp.features(jnp.asarray(x), jnp.asarray(history))
    np.testing.assert_allclose(
        np.column_stack((simulated[:-1], simulated[1:])), expected, atol=2e-6
    )


def test_ppo_advantages_cut_terminal_bootstrap() -> None:
    # Two consecutive one-step episodes. Only the second can bootstrap the final value.
    value = jnp.array([[0.3], [0.2]])
    reward = jnp.array([[1.0], [2.0]])
    result = amp.advantages(reward, value, jnp.array([3.0]), jnp.array([[True], [False]]))
    np.testing.assert_allclose(result, [[0.7], [2.0 + 0.99 * 3.0 - 0.2]], atol=1e-6)
