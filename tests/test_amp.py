"""Numerical checks for the residual actor, AMP inputs and PPO rollout boundaries."""

import hashlib
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from scipy.spatial.transform import Rotation

from cinema import amp, policy, priors, scenes
from cinema import physics as ph


def _constant_actor(mean: tuple[float, ...], value: float, width: int = 2) -> dict:
    return {
        "w0": jnp.zeros((58, width)),
        "b0": jnp.zeros(width),
        "w1": jnp.zeros((width, width)),
        "b1": jnp.zeros(width),
        "w2": jnp.zeros((width, 5)),
        "b2": jnp.array([*mean, value]),
    }


def test_expert_and_online_features_agree() -> None:
    # A nontrivial initial heading separates body and world velocity conventions.
    t = np.arange(8) * ph.DT
    v = np.array([3.0, -1.0, 2.0])
    p = t[:, None] * v
    r = Rotation.from_euler("z", (np.pi / 2 + 0.6 * t)[:, None])
    target = np.column_stack((1 - t, 2 * t, t**2))
    motion = priors.Motion(t, p, r.as_quat(), target, {})
    pairs = priors.transitions(motion, yaw_copies=1)
    x = np.zeros((len(t), 17))
    x[:, :3], x[:, 3:7], x[:, 7:10], x[:, 12] = p, motion.quaternion, v, 0.6
    rel = target - p
    h = np.stack([rel[[max(0, i - j) for j in range(4)]] for i in range(len(t))])
    features = amp.features(jnp.asarray(x), jnp.asarray(h))
    online = np.column_stack((features[:-1], features[1:]))
    np.testing.assert_allclose(online, pairs, atol=1e-6)
    np.testing.assert_allclose(online[0, 6:9], [-1, -3, 2], atol=1e-6)

    prev = ph.HOVER + policy.SCALE * jnp.array([0.2, -0.3, 0.5, 0.1])
    obs = amp.observation(
        jnp.asarray(x), jnp.tile(prev, (len(t), 1)), jnp.asarray(h), jnp.zeros((len(t), 0, 3))
    )
    assert obs.shape == (len(t), 58)
    np.testing.assert_allclose(obs[0, :6], [0, -1, 0, 1, 0, 0], atol=1e-6)
    np.testing.assert_allclose(obs[0, 6:12], [0.75, -0.25, 0.5, 0, 0, 0.12])
    np.testing.assert_allclose(obs[0, 12:16], [0.2, -0.3, 0.5, 0.1], atol=1e-6)
    np.testing.assert_allclose(obs[4, 16:28], rel[4:0:-1].ravel() / 3, atol=1e-6)
    np.testing.assert_allclose(obs[0, 28], 1)


def test_sector_distances_use_nearest_forward_intersection() -> None:
    x = jnp.zeros((1, 17)).at[0, :2].set(jnp.array([1.0, -2.0]))
    pillars = jnp.array([[[6.0, -2.0, 1.0], [3.0, -2.0, 0.5]]])
    rays = amp.distances(x, pillars)
    assert rays.shape == (1, 30)
    np.testing.assert_allclose(rays[0, 0], 1.5)
    np.testing.assert_allclose(rays[0, 15], 11.0)
    np.testing.assert_allclose(amp.distances(x, pillars[:, :0])[0, 0], 9.0)


def test_reward_camera_axes_distance_and_terminals() -> None:
    x = jnp.zeros((5, 17)).at[:, 6].set(1.0).at[2, 7:9].set(jnp.array([3.0, 4.0]))
    prev = jnp.tile(ph.HOVER, (5, 1))
    cmd = prev.at[0, 1].add(2.0)
    rel = jnp.array([[1, 0, 0], [5, 0, 0], [-1, 0, 0], [1, 1, 0], [1, 0, 1]], dtype=float)
    reward = amp.reward(x, cmd, prev, rel, jnp.arange(5) == 2, jnp.arange(5) == 1)
    # At 45 degrees the horizontal ray is inside the camera, the vertical one outside.
    diagonal = 2 + 2.5 * 135 / 160 + 1.5
    expected = [6 - 0.0002 * (2 + 4), 4 + 20, 2 + 1.5 - 6 - 260, diagonal, diagonal - 6]
    np.testing.assert_allclose(reward, expected, atol=1e-6)


def test_gae_resets_on_terminal_but_bootstraps_open_rollout() -> None:
    reward = jnp.array([[1.0, 2.0], [0.5, 0.0], [-1.0, 3.0]])
    value = jnp.array([[0.1, -1.0], [0.4, 0.7], [10.0, -0.1]])
    done = jnp.array([[False, False], [True, False], [False, True]])
    last = jnp.array([2.0, 1000.0])
    expected = np.zeros((3, 2))
    expected[2] = [-1 - 10 + 0.99 * 2, 3 + 0.1]
    expected[1] = [0.5 - 0.4, -0.7 - 0.99 * 0.1 + 0.99 * 0.95 * expected[2, 1]]
    expected[0] = [0.9 + 0.99 * 0.4, 3.0 + 0.99 * 0.7] + 0.99 * 0.95 * expected[1]
    np.testing.assert_allclose(amp.advantages(reward, value, last, done), expected, atol=1e-6)


def test_raw_gaussian_ratio_clipping_and_value_head() -> None:
    mean = (20.0, -20.0, 0.0, 0.0)
    actor = _constant_actor(mean, 0.5)
    z = jnp.zeros((4, 58))
    raw = jnp.tile(jnp.asarray(mean) + amp.STD * jnp.array([2, 0, -1, 1]), (4, 1))
    # Saturated tanh actions cannot be inverted to recover this finite Gaussian sample.
    likelihood = amp.logprob(raw, jnp.asarray(mean))
    np.testing.assert_allclose(likelihood, -3.0)
    adv = jnp.array([1.0, 1.0, -1.0, -1.0])
    returns = jnp.array([1.5, 1.5, -0.5, -0.5])
    _, same = amp.ppo_loss(actor, z, raw, likelihood, adv, returns)
    np.testing.assert_allclose(same, [0.0, 1.0, 0.0], atol=1e-6)
    ratio = np.array([1.5, 0.5, 1.5, 0.5])
    old = likelihood - jnp.log(ratio)
    loss, stats = amp.ppo_loss(actor, z, raw, old, adv, returns)
    pg = -(1.2 + 0.5 - 1.5 - 0.8) / 4
    np.testing.assert_allclose(stats, [pg, 1.0, (ratio - 1 - np.log(ratio)).mean()], atol=1e-6)
    np.testing.assert_allclose(loss, pg + 0.5, atol=1e-6)


def test_discriminator_labels_and_expert_gradient_penalty() -> None:
    # For D(x) = relu(x), only the positive expert contributes to the penalty.
    params = {f"w{i}": jnp.ones((1, 1)) for i in range(3)}
    params.update({f"b{i}": jnp.zeros(1) for i in range(3)})
    real = jnp.array([[2.0], [-1.0]])
    fake = jnp.array([[-2.0], [-1.0]])
    loss, grad = jax.value_and_grad(amp.discriminator_loss)(params, real, fake)
    np.testing.assert_allclose(loss, 1 + 1 + 10 / 2)
    np.testing.assert_allclose(grad["w2"], [[2 + 10]])


def _short_scene() -> scenes.Scene:
    initial = jnp.zeros((1, 17)).at[0, 2].set(1.0).at[0, 6].set(1.0)
    initial = initial.at[0, 13:].set(ph.rpm(ph.MASS * 9.81 / 4))
    ref = jnp.tile(initial, (3, 1, 1)).at[:, :, 13:].set(ph.HOVER)
    target = jnp.array([[[1.0, 0, 1]], [[1.1, 0, 1]], [[1.2, 0, 1]]])
    return scenes.Scene(ref, target, jnp.zeros((1, 0, 3)), initial, jnp.array([[1.0, 0, 0, 0]]))


def test_collection_keeps_terminal_pair_before_reset() -> None:
    s = _short_scene()
    p = _constant_actor((20.0, -20.0, 0.0, 0.0), 0.5)
    tracker = policy.init(jax.random.key(3), 4)
    carry = amp.reset(s, jnp.array([0]))
    _, data, last = amp.collect(tracker, p, s, carry, jax.random.key(4), 3)
    z, raw, old, _, _, pairs, done, crash = data
    np.testing.assert_array_equal(done[:, 0], [False, True, False])
    assert not np.any(crash)
    np.testing.assert_allclose(last, 0.5)
    np.testing.assert_allclose(z[0], z[2])
    np.testing.assert_allclose(pairs[0, 0, 24:], pairs[1, 0, :24], atol=1e-6)
    assert pairs[1, 0, 36] > 1.19 and pairs[2, 0, 12] == 1.0
    assert raw[0, 0, 0] > 15
    mu, _ = amp.actor(p, z)
    np.testing.assert_allclose(amp.logprob(raw, mu), old, atol=1e-5)


def test_ppo_amp_update_ratio_and_style_reward() -> None:
    s = _short_scene()
    tracker = policy.init(jax.random.key(3), 4)
    carry = amp.reset(s, jnp.array([0]))
    p = _constant_actor((0.0, 0.0, 0.0, 0.0), 0.0)
    # D = 0.5 everywhere. Its score, gradient penalty and two label losses are known.
    d = dict(p, w0=jnp.zeros((48, 2)), w2=jnp.zeros((2, 1)), b2=jnp.array([0.5]))
    opt = optax.adam(0.0001)
    update = amp.make_update(opt, opt, horizon=5)
    state = (p, opt.init(p), d, opt.init(d), carry)
    expert = jnp.asarray(priors.expert_pairs("orbit", yaw_copies=1))
    state, metrics = update(
        state, tracker, s, expert, jnp.zeros(48), jnp.ones(48), jax.random.key(7)
    )
    p_new, p_adam, d_new, d_adam, _ = state
    assert int(p_adam[0].count) == 5 and int(d_adam[0].count) == 1
    assert p_new["b2"][-1] > 0 and d_new["b2"][0] < 0.5
    assert np.isfinite(metrics).all()
    np.testing.assert_allclose(metrics[1:4], [1 - (0.5 - 1) ** 2 / 4, 0, 2.5])


def test_checkpoint_is_bound_to_correct_tracker_and_style(tmp_path: Path) -> None:
    tracker = tmp_path / "actor.npz"
    tracker.write_bytes(b"frozen policy")
    path = tmp_path / "residual.npz"
    digest = hashlib.sha256(tracker.read_bytes()).hexdigest()
    params = _constant_actor((0.0, 0.0, 0.0, 0.0), 0.0, width=128)
    np.savez(path, style="orbit", tracker_sha256=digest, **{f"p_{k}": v for k, v in params.items()})
    assert amp.load(path, "orbit", tracker).keys() == params.keys()
    with pytest.raises(ValueError):
        amp.load(path, "corkscrew", tracker)
    tracker.write_bytes(b"different policy")
    with pytest.raises(ValueError):
        amp.load(path, "orbit", tracker)
    tracker.write_bytes(b"frozen policy")
    params["b2"] = params["b2"].at[0].set(jnp.nan)
    np.savez(path, style="orbit", tracker_sha256=digest, **{f"p_{k}": v for k, v in params.items()})
    with pytest.raises(ValueError, match="b2"):
        amp.load(path, "orbit", tracker)
