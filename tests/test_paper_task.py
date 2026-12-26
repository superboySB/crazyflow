"""Regression tests for the unscaled paper task and the CPU benchmark counters."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from cinema import amp
from cinema import paper_task as task
from cinema.paper_metrics import score
from cinema.viewer import visibility


def _state(batch):
    return jnp.zeros((batch, 17)).at[:, 2].set(1.0).at[:, 6].set(1.0)


def test_world_observation_and_body_features():
    x = _state(2).at[0, 3:7].set(jnp.array([0, 0, 1, 1]) / jnp.sqrt(2))
    x = x.at[:, 7:13].set(jnp.array([3, 1, -2, -3, 4, 5]))
    prev = jnp.array([[10, -1, 0.5, -0.5], [12, 0.2, 0.3, 0.4]])
    h = jnp.arange(24.0).reshape(2, 4, 3)
    z = jax.jit(task.observation)(x, prev, h, jnp.empty((2, 0, 3)))
    f = jax.jit(task.features)(x, h)
    assert z.shape == (2, 58) and f.shape == (2, 24)
    np.testing.assert_allclose(z[0, :6], [0, -1, 0, 1, 0, 0], atol=1e-6)
    np.testing.assert_allclose(z[:, 6:12], x[:, 7:13])
    np.testing.assert_allclose(z[:, 12:16], prev)
    np.testing.assert_allclose(z[:, 16:28], h.reshape(2, 12))
    np.testing.assert_allclose(z[0, 28:], z[1, 28:])
    np.testing.assert_allclose(f[:, :6], z[:, :6], atol=1e-6)
    np.testing.assert_allclose(f[0, 6:12], [1, -3, -2, -3, 4, 5], atol=1e-6)
    np.testing.assert_allclose(f[:, 12:], h.reshape(2, 12))


def test_signed_gaps_half_rays_behind_and_masked_pillars():
    x = _state(2).at[1, :2].set(jnp.array([2, -1]))
    pillars = jnp.array([[[0, 4, 1], [0, 0, 0]], [[6, -1, 1], [2, 7, 2]]], dtype=float)
    fan = jax.jit(task.sectors)(x, pillars)
    assert fan.shape == (2, 30)
    np.testing.assert_allclose(fan[0, [7, 22]], [-1, 3], atol=1e-6)
    # Independently project each center onto the positive half of the ray.
    for b in range(2):
        p = np.asarray(x[b, :2])
        for i, angle in enumerate(np.deg2rad(np.arange(6, 360, 12))):
            d = np.array([np.cos(angle), np.sin(angle)])
            gaps = [(np.copysign(10, v) - q) / v for q, v in zip(p, d) if abs(v) > 1e-6]
            for cx, cy, radius in np.asarray(pillars[b]):
                if radius > 0:
                    offset = [cx, cy] - p
                    gaps.append(np.linalg.norm(offset - max(0, offset @ d) * d) - radius)
            np.testing.assert_allclose(fan[b, i], min(gaps), atol=5e-6)
    wall = task.sectors(x, pillars[:, :0])
    np.testing.assert_allclose(wall[:, 0], np.array([10, 8]) / np.cos(np.deg2rad(6)))
    np.testing.assert_allclose(wall[1, [7, 22]], [11, 9])


def test_camera_and_occlusion_agree_with_replay():
    rng = np.random.default_rng(42)
    b = 120
    x = _state(b).at[:, :3].set(rng.uniform([-5, -5, -1], [5, 5, 4], (b, 3)))
    x = x.at[:, 3:7].set(Rotation.random(b, random_state=rng).as_quat())
    rel = jnp.asarray(rng.normal(size=(b, 3)) * 3)
    pillars = np.array([[0, 0, 1], [1, 2, 0.3], [-2, -2, 1], [0, 1, 0]])
    view, hidden = visibility(np.asarray(x), np.asarray(rel + x[:, :3]), pillars)
    m = jax.jit(task.metrics)(x, rel, jnp.broadcast_to(pillars, (b, 4, 3)))
    np.testing.assert_array_equal(m["in_view"], view)
    np.testing.assert_array_equal(m["occluded"], hidden)
    optical = Rotation.from_quat(x[:, 3:7]).apply(np.array([1, 0, 0]))
    angle = np.arccos(np.sum(optical * rel, axis=-1) / np.linalg.norm(rel, axis=-1))
    np.testing.assert_allclose(m["framing_rad"], angle, atol=2e-6)


def test_fov_slab_segment_and_visibility_priority():
    x = _state(8).at[5:7, 2].set(4.0)
    rel = jnp.array(
        [[2, 0, 0], [2, 2, 0], [2, 0, 2], [-2, 0, 0], [1, 0, 0], [2, 0, 0], [2, 0, -2], [0, 0, 0]],
        dtype=float,
    )
    obs = jnp.array(
        [
            [1, 0.5, 0.5],
            [1, 0, 0.5],
            [1, 0, 0.5],
            [-1, 0, 0.5],
            [2, 0, 0.5],
            [1, 0, 0.5],
            [1, 0, 0.5],
            [1, 0, 0.5],
        ]
    )[:, None]
    m = task.metrics(x, rel, obs)
    np.testing.assert_array_equal(m["in_view"], [1, 1, 0, 0, 1, 1, 0, 0])
    np.testing.assert_array_equal(m["occluded"], [1, 0, 1, 1, 0, 0, 1, 0])
    np.testing.assert_array_equal(m["image_valid"], [1, 1, 1, 0, 1, 1, 1, 0])
    np.testing.assert_allclose(m["image_x"][1], -1 / np.tan(np.deg2rad(50)))
    np.testing.assert_allclose(m["image_y"][2], -1 / np.tan(np.deg2rad(38)))
    np.testing.assert_allclose(m["framing_rad"][7], np.pi / 2)
    np.testing.assert_allclose(m["min_clearance"][[4, 7],], [1 - 0.295, -0.295], atol=1e-6)
    assert all(np.isfinite(a).all() for a in m.values())
    flags = jnp.zeros(len(x), dtype=bool)
    u = jnp.zeros((len(x), 4))
    r = task.reward_terms(x, u, u, rel, obs, flags, flags)
    np.testing.assert_allclose(r["visibility"], [-1, 0, -6, -6, 0, 0, -6, -6])


def test_reward_plateau_jump_continuous_tail_and_no_clipping():
    x = _state(5)
    u = jnp.zeros((5, 4))
    empty = jnp.empty((5, 0, 3))
    flags = jnp.zeros(5, dtype=bool)
    rel = jnp.zeros((5, 3)).at[:, 0].set(jnp.array([1.999, 2, 3.5, 5, 8]))
    args = (x, u, u, rel, empty, flags, flags)
    terms = jax.jit(task.reward_terms)
    np.testing.assert_allclose(terms(*args)["tracking"], [2, 1, 0.5, 0, -1])
    np.testing.assert_allclose(terms(*args, continuous=True)["tracking"], [2, 2, 1, 0, -2])
    np.testing.assert_allclose(terms(*args)["avoidance"], 1.5)
    angles = np.deg2rad([19.99, 20.01, 45, 90, 180])
    rel = jnp.asarray(np.stack([np.cos(angles), np.sin(angles), np.zeros(5)], axis=1))
    args = (x, u, u, rel, empty, flags, flags)
    expected = [2.5, 159.99 / 160, 135 / 160, 90 / 160, 0]
    np.testing.assert_allclose(terms(*args)["framing"], expected, atol=1e-6)
    continuous = jax.jit(task.reward)(*args, continuous=True)
    np.testing.assert_allclose(continuous, amp.reward(x, u, u, rel, flags, flags), atol=1e-6)


def test_physical_effort_obstacle_and_termination_terms():
    x = _state(3).at[:, 7:13].set(jnp.array([3, 0, 4, 1, 2, -3]))
    prev = jnp.broadcast_to(jnp.array([10.0, 1.0, 0.0, -1.0]), (3, 4))
    u = prev + jnp.array([1.0, -2.0, 0.0, 0.5])
    obs = jnp.broadcast_to(
        jnp.array([[0.0, 2.0, 1.0], [0.0, 3.0, 1.0], [0.0, 0.0, 0.0]]), (3, 3, 3)
    )
    args = (
        x,
        u,
        prev,
        jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0]), (3, 3)),
        obs,
        jnp.array([1, 1, 0], bool),
        jnp.array([0, 1, 1], bool),
    )
    r = task.reward_terms(*args)
    np.testing.assert_allclose(r["avoidance"], 1.5 * (1 - np.exp(-1) - np.exp(-2)), atol=1e-6)
    np.testing.assert_allclose(r["body_rates"], -1e-4 * (5e-4 * 5 + 2e-4 * 9), rtol=1e-6)
    np.testing.assert_allclose(r["smoothness"], -2e-4 * (2 + 6 + 0.75), rtol=1e-6)
    np.testing.assert_allclose(r["crash"], [-260, -260, 0])
    np.testing.assert_allclose(r["success"], [0, 0, 20])
    np.testing.assert_allclose(jax.jit(task.reward)(*args), sum(r.values()), atol=1e-5)


def _recording(steps, batch):
    x = np.zeros((steps + 1, batch, 17))
    x[..., 2], x[..., 6] = 1, 1
    u = np.zeros((steps + 1, batch, 4))
    u[-1] = np.nan
    gap = np.ones((steps + 1, batch))
    target = x[..., :3] + [1, 0, 0]
    obs = np.zeros((batch, 1, 3))
    return x, u, gap, target, obs


def test_contact_categories_frame_denominators_and_padding():
    x, u, gap, target, obs = _recording(4, 6)
    gap[2, 1:5] = -0.01
    gap[0, 5] = -0.1
    target[2, 1, 0] = 0.28
    obs[2, 0] = [-1.12, 0, 1]
    x[2, 2, 0] = -0.06
    target[1:3, 2, 0] = -2
    x[2, 3, 2] = 0.05
    target[0, 5, 0] = 0.1
    x[3:, 1:5] = np.nan
    u[2:, 1:5] = np.nan
    result = score(x, u, gap, target, obs)
    expected = {
        "valid": [4, 2, 2, 2, 2, 0],
        "complete": [1, 0, 0, 0, 0, 0],
        "contact": [0, 1, 1, 1, 1, 1],
        "initial_contact": [0, 0, 0, 0, 0, 1],
        "subject_contact": [0, 1, 0, 0, 0, 1],
        "obstacle_contact": [0, 0, 1, 0, 0, 0],
        "collision": [0, 1, 1, 0, 0, 0],
        "boundary": [0, 0, 0, 1, 0, 0],
        "unclassified": [0, 0, 0, 0, 1, 0],
        "fov_lost": [0, 0, 2, 1, 0, 0],
        "occluded": [0, 0, 2, 0, 0, 0],
        "failure": [0, 1, 2, 1, 0, 0],
        "failure_sum": [0, 1, 5, 1, 0, 0],
        "missed": [0, 0, 2, 1, 0, 0],
        "framed": [4, 2, 0, 1, 2, 0],
    }
    for key, values in expected.items():
        np.testing.assert_array_equal(result[key], values, err_msg=key)
    assert all(a.shape == (6,) and np.isfinite(a).all() for a in result.values())
    np.testing.assert_allclose(result["min_distance"][[1, 5]], [0.28, 0.1])
    assert result["failure"].sum() / result["valid"].sum() == pytest.approx(4 / 12)


def test_distance_image_angles_and_kinematics():
    x, u, gap, target, obs = _recording(3, 1)
    x[:, 0, 0] = [0, 0.03, 0.07, 0.12]
    x[:, 0, 7] = [1, 2, 3, 3]
    target[:, 0, :] = x[:, 0, :3] + [[0.5, 0, 0], [1, 0, 0], [1, 1, 0], [-4, 0, 0]]
    u[:3, 0, 0] = [5, 10, 5]
    m = score(x, u, gap, target, obs[:, :0])
    r = 1 / np.tan(np.deg2rad(50))
    d = np.array([1, np.sqrt(2), 4])
    expected = {
        "distance": d.mean(),
        "distance_std": d.std(),
        "min_distance": 0.5,
        "standoff_mae": (d - 1).mean(),
        "excess_distance": 2 / 3,
        "frame_deg": 75,
        "image_error": r / 2,
        "image_mse": r**2 / 2,
        "image_variance": r**2 / 4,
        "framed": 1,
        "image_valid": 2,
        "path_length": 0.12,
        "mean_speed": 8 / 3,
        "peak_speed": 3,
        "peak_acceleration": 50,
        "delta_action": 0.25,
    }
    for key, value in expected.items():
        assert m[key][0] == pytest.approx(value), key


def test_reject_bad_inputs_and_nonfinite_valid_samples():
    x, u, gap, target, obs = _recording(2, 1)
    with pytest.raises(ValueError):
        score(x, u[:-1], gap, target, obs)
    with pytest.raises(ValueError):
        score(x, u, gap[:, 0], target, obs)
    target[1, 0, 0] = np.nan
    with pytest.raises(FloatingPointError):
        score(x, u, gap, target, obs)
