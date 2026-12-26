"""Direct S12-to-CTBR actor, closed-loop PPO transitions and BPTT."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from cinema import amp, direct, direct_bptt, direct_ppo, paper_scenes, paper_task
from cinema import physics as ph
from cinema.scenes import Scene


@pytest.fixture(scope="module")
def actor():
    return amp.init(jax.random.key(24), direct.DIMS, 0.07)


def test_strict_checkpoint_and_action_contract(tmp_path, actor):
    path = tmp_path / "actor.npz"
    direct.save(path, actor, "local", "track", 50)
    p, mode, style = direct.load(path)
    assert (mode, style) == ("local", "track")
    assert set(p) == set(actor)
    for name in p:
        np.testing.assert_array_equal(p[name], actor[name])
    for corrupt in (
        {"w0": p["w0"][:-1]},
        {"b2": p["b2"][:-1]},
        {"w1": p["w1"].at[0, 0].set(jnp.nan)},
    ):
        direct.save(path, p | corrupt, mode, style, 50)
        with pytest.raises(ValueError):
            direct.load(path)
    direct.save(path, p, "unknown", style, 50)
    with pytest.raises(ValueError):
        direct.load(path)
    direct.save(path, p, mode, "unknown", 50)
    with pytest.raises(ValueError):
        direct.load(path)
    for shape in ((58,), (2, 57), (2, 59), (1, 2, 58)):
        with pytest.raises(ValueError):
            direct.encode(jnp.zeros(shape), mode)
    # The last output is the critic. Only four means may reach the actuators.
    s = paper_scenes.batch(5, 2, 0.2)
    x, u, h = direct.initialize(s.initial, s.target[0])
    z = direct.observe(x, u, h, s.obstacles, mode)
    assert z.shape == (2, 58)
    np.testing.assert_array_equal(z[:, 12:16], u)
    np.testing.assert_array_equal(z[:, 16:28], h.reshape(2, 12))
    alt = x.copy()
    alt[:, 13:] = 0.0
    np.testing.assert_array_equal(direct.observe(alt, u, h, s.obstacles, mode), z)
    forced = p | {"w2": jnp.zeros_like(p["w2"]), "b2": jnp.array([15.0, -15.0, 15.0, -15.0, 42.0])}
    expected = [ph.HIGH[0], ph.LOW[1], ph.HIGH[2], ph.LOW[3]]
    np.testing.assert_allclose(direct.action(forced, z, mode), np.tile(expected, (2, 1)))


@pytest.mark.parametrize("mode", ["local", "range"])
def test_local_encoder_invariance_to_joint_heading_and_fan_rotation(mode):
    rng = np.random.default_rng(13)
    z = rng.normal(size=(2, 58)).astype(np.float32)
    rot = Rotation.from_euler("xyz", [[0.12, 0.36, 0.2], [-0.3, 0.6, 2.76]])
    z[:, :6] = rot.as_matrix()[:, :2].reshape(2, 6)
    z[:, 16:28] = np.tile([1.0, 0.2, -0.1], 4)
    # Rotate the entire scene by three sector widths, keeping body rates and
    # previous body commands fixed. One heading crosses the ±pi branch cut.
    yaw = Rotation.from_euler("z", 3.0 * np.pi / 15)
    rotated = z.copy()
    rotated[:, :6] = (yaw * rot).as_matrix()[:, :2].reshape(2, 6)
    rotated[:, 6:9] = yaw.apply(z[:, 6:9])
    rotated[:, 16:28] = yaw.apply(z[:, 16:28].reshape(-1, 3)).reshape(2, 12)
    rotated[:, 28:] = np.roll(z[:, 28:], 3, axis=1)
    base = direct.encode(jnp.array(z), mode)
    assert base.shape == (2, 58)
    np.testing.assert_allclose(direct.encode(jnp.array(rotated), mode), base, atol=5e-6)
    np.testing.assert_allclose(base[:, 19:28], 0.0, atol=1e-6)
    z[:, :6] = Rotation.from_euler("y", np.pi / 2).as_matrix()[:2].reshape(6)
    assert np.isfinite(direct.encode(jnp.array(z), mode)).all()


def test_reference_free_and_causal_control(actor):
    scene = paper_scenes.batch(3, 2, 0.2, count=5)
    assert scene.ref is None
    x, u, gap = direct.fly(actor, scene, "local")
    cutoff = 5
    altered = scene.target.copy()
    altered[cutoff:] += np.array([0.6, -0.4, 0.1])
    poisoned = scene._replace(target=altered, ref=np.full_like(scene.target, np.nan))
    xx, uu, _ = direct.fly(actor, poisoned, "local")
    assert np.isfinite(x).all() and np.isfinite(gap).all() and np.isfinite(xx).all()
    np.testing.assert_array_equal(u[:cutoff], uu[:cutoff])
    np.testing.assert_array_equal(x[: cutoff + 1], xx[: cutoff + 1])
    assert not np.allclose(u[cutoff:], uu[cutoff:])


def _short_rollout():
    x = jnp.zeros((3, 17)).at[:, 2].set(1.2).at[:, 6].set(1.0)
    x = x.at[:, 13:].set(ph.rpm(ph.MASS * 9.81 / 4))
    target = jnp.tile(jnp.array([1.0, 0.0, 1.2]), (3, 3, 1))
    # Worlds 0 and 1 reach the time limit on the next sample. Only 0 crashes.
    target = target.at[2, :, 0].set(jnp.array([0.1, 1.25, 1.5]))
    return Scene(
        None, target, jnp.zeros((3, 0, 3)), x, jnp.tile(jnp.array([1.0, 0.0, 0.0, 0.0]), (3, 1))
    )


def test_ppo_crash_timeout_reset_and_pre_reset_transition(actor):
    scene = _short_rollout()
    ids, t, x, prev, h = amp.reset(scene, jnp.arange(3))
    t = t.at[:2].set(1)
    p = jax.tree.map(jnp.zeros_like, actor)
    p["b2"] = p["b2"].at[0].set(0.05)
    state, batch, _ = direct_ppo.collect(
        p, scene, (ids, t, x, prev, h), jax.random.key(65), 1, "raw", jnp.zeros(4), False
    )
    z, raw, mu, _, reward, pairs, done, crash = batch
    assert z.shape == (1, 3, 58) and raw.shape == mu.shape == (1, 3, 4)
    np.testing.assert_array_equal(done[0], [True, True, False])
    np.testing.assert_array_equal(crash[0], [True, False, False])
    assert reward[0, 0] < reward[0, 2] < reward[0, 1]
    # A transition ending at a reset still contains the actual pre-reset endpoint.
    np.testing.assert_allclose(pairs[0, :, 36], [0.1, 1.25, 1.0], atol=1e-6)
    new_ids, time, x_new, commands, history = state
    np.testing.assert_array_equal(time, [0, 0, 1])
    np.testing.assert_array_equal(x_new[:2], scene.initial[new_ids[:2]])
    np.testing.assert_allclose(commands[:2], prev[:2], atol=1e-6)
    assert commands[2, 0] > prev[2, 0]
    np.testing.assert_allclose(history[:2], h[:2], atol=1e-6)
    np.testing.assert_allclose(pairs[0, :, :24], paper_task.features(x, h), atol=1e-6)


def test_ppo_loss_uses_gaussian_sample_before_command_saturation(actor):
    z = jnp.ones((2, 58))
    mean, v = amp.actor(actor, z)
    std = jnp.array([0.4, 0.3, 0.2, 0.1])
    sample = mean + std * jnp.array([[5.0, 0.0, 0.0, 0.0], [-5.0, 0.0, 0.0, 0.0]])
    adv = jnp.array([1.0, -1.0])
    target = v + 1.0
    old = mean.at[:, 0].add(-0.1)
    value, stats = direct_ppo.loss(actor, z, sample, old, adv, target, std)
    log_ratio = 0.5 * jnp.sum(((sample - old) / std) ** 2 - ((sample - mean) / std) ** 2, axis=1)
    # First sample clips at 1.2; negative advantage clips the second at 0.8.
    assert log_ratio[0] > np.log(1.2) and log_ratio[1] < np.log(0.8)
    np.testing.assert_allclose(stats[:2], [-0.2, 1.0], atol=1e-6)
    np.testing.assert_allclose(value, 0.3, atol=1e-6)


def test_bptt_rollout_matches_deployed_actor_and_has_finite_gradient(actor):
    scene = jax.tree.map(jnp.asarray, paper_scenes.batch(3, 2, 0.2, count=5))
    args = SimpleNamespace(mode="local", horizon=4, decay=0.985, radius=0.8, safety=1.0)
    state = amp.reset(scene, jnp.arange(2))

    def loss(p):
        return direct_bptt.forward(p, scene, state, args)

    (value, (stats, carry, done)), grad = jax.jit(jax.value_and_grad(loss, has_aux=True))(actor)
    assert np.isfinite(value) and np.isfinite(stats).all()
    assert all(np.isfinite(g).all() for g in grad.values())
    assert jnp.linalg.norm(grad["w0"]) > 0 and jnp.linalg.norm(grad["w2"]) > 0
    np.testing.assert_array_equal(grad["w2"][:, -1], 0.0)
    x, u, _ = direct.fly(actor, scene, "local")
    np.testing.assert_array_equal(carry[1], [4, 4])
    np.testing.assert_allclose(carry[2][:, :13], x[4, :, :13], atol=3e-6)
    np.testing.assert_allclose(carry[2][:, 13:], x[4, :, 13:], atol=0.01)
    np.testing.assert_allclose(carry[3], u[3], atol=2e-5)
    np.testing.assert_array_equal(done, [False, False])


def test_exact_tangent_cannot_contaminate_policy_gradient():
    # The +x ray grazes the unit pillar at (2, 0). Distance is defined while
    # the derivative of the square root of the discriminant would be singular.
    x = _short_rollout().initial[:1]
    prev = ph.HOVER[None]
    h = jnp.zeros((1, 4, 3))
    obstacles = jnp.array([[[2.0, 1.0, 1.0]]])

    def first_ray(state):
        return direct.observe(state, prev, h, obstacles, "range")[0, 28]

    distance, gradient = jax.value_and_grad(first_ray)(x)
    np.testing.assert_allclose(distance, 2.0, atol=1e-6)
    np.testing.assert_array_equal(gradient, 0.0)


def test_bptt_barrier_and_framing_penalize_independent_failures():
    scene = _short_rollout()
    cmd = jnp.tile(ph.HOVER, (3, 1))
    offsets = jnp.array([[1.0, 0, 0], [1.0, 0, 0], [-1.0, 0, 0]])
    clearance = jnp.array([1.0, -0.01, 1.0])
    scores = direct_bptt.objective(
        scene.initial, cmd, cmd, offsets, clearance, jnp.zeros((3, 3)), 1.0, 1.0
    )
    assert scores[0, 0] < scores[1, 0] and scores[0, 0] < scores[2, 0]
    np.testing.assert_array_equal(scores[:, 3], [0.0, 1.0, 0.0])
