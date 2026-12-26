"""Independent checks of the lattice, reference interpolation and planning losses."""

import jax
import jax.numpy as jnp
import numpy as np
from numpy.polynomial import Polynomial

from rgb_yopo import data, planner, world


def test_quintic_reproduces_pva_and_integrated_squared_jerk():
    # Start with known polynomials, derive their boundaries, then reconstruct.
    T = planner.DURATION
    rng = np.random.default_rng(171)
    polys = [Polynomial(c) for c in rng.uniform(-1, 1, (3, 6))]

    def state(t):
        return np.array([[p.deriv(i)(t) for p in polys] for i in range(3)])

    boundary = np.vstack((state(0), state(T)))
    times = np.array([0, 0.02, 0.1, 0.5 * T, 0.7 * T, T])
    result = planner.weights(times) @ boundary
    np.testing.assert_allclose(result, [state(t) for t in times], atol=5e-6)
    # A new segment starting at the 100 ms replan must match all three derivatives.
    following = np.vstack((result[2], rng.normal(size=(3, 3))))
    np.testing.assert_allclose(planner.weights([0])[0] @ following, state(0.1), atol=1e-6)
    exact = sum((p.deriv(3) ** 2).integ()(T) for p in polys)
    np.testing.assert_allclose(np.square(planner.JERK @ boundary).sum(), exact, rtol=1e-6)
    for table, offset in [(planner.POINTS, 1), (planner.PATH, 0)]:
        t = np.linspace(0, T, len(table) + offset)[offset:]
        np.testing.assert_allclose(
            table @ boundary, np.column_stack([p(t) for p in polys]), atol=2e-6
        )


def test_metric_previous_pose_in_current_axes_and_observation_scale():
    z90 = jnp.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    x90 = jnp.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])
    pos = jnp.array([[6.0, 5.0, 4.0], [1.0, 1.0, 1.0]])
    previous = pos.at[0].add(jnp.array([1.0, 2.0, 3.0]))
    pose = data.relative_pose(previous, jnp.stack((z90, x90)), pos, jnp.stack((x90, x90)))
    # q_x(-90) q_z(90) in xyzw order. Translations are not divided by speed.
    np.testing.assert_allclose(pose[0], [-0.5, 0.5, 0.5, 0.5, 1, 3, -2], atol=1e-6)
    np.testing.assert_allclose(pose[1], [0, 0, 0, 1, 0, 0, 0], atol=1e-6)
    obs = jnp.zeros((2, 3, 3)).at[:, 2].set(jnp.array([[0, 6, 8], [1, 0, 0]]))
    scaled = planner.normalize(obs.at[:, 0, 0].set(1.5).at[:, 1, 2].set(-3.0))
    np.testing.assert_allclose(scaled[:, :6], [[0.5, 0, 0, 0, 0, -1]] * 2)
    np.testing.assert_allclose(scaled[:, 6:], [[0, 0.6, 0.8], [0.2, 0, 0]])


def _decode(raw, obs):
    """Double-precision geometric reference for all 3 rows and 5 columns."""
    endpoints = []
    for i, values in enumerate(np.tanh(raw[:, :9])):
        yaw = np.deg2rad(36 - 18 * (i % 5))
        pitch = np.deg2rad(20 - 20 * (i // 5))

        def ray(y, p):
            return np.array([np.cos(y) * np.cos(p), np.sin(y) * np.cos(p), np.sin(p)])

        forward = ray(yaw, pitch)
        left = ray(yaw + np.pi / 2, 0)
        frame = np.stack([forward, left, np.cross(forward, left)])
        endpoint = ray(yaw + np.deg2rad(15 * values[0]), pitch + np.deg2rad(15 * values[1]))
        position = endpoint * (1 + values[2]) * 2.5
        derivatives = 3 * values[3:].reshape(2, 3) @ frame
        endpoints.append(np.vstack((np.zeros(3), obs[:2], position, derivatives)))
    return np.array(endpoints)


def test_decode_and_rerank_only_the_eight_highest_logits():
    rng = np.random.default_rng(938)
    pred = rng.uniform(-0.5, 0.5, (2, 15, 11))
    obs = rng.normal(size=(2, 3, 3))
    # Make the lowest-risk primitive ineligible, and rank the intended winner eighth.
    pred[:, :, 9] = np.stack((np.arange(15), np.roll(np.arange(14, -1, -1), 3)))
    pred[:, :, 10] = np.where(pred[:, :, 9] > 7, 100, 0)
    pred[[0, 1], [7, 10], 10] = 40
    curves, costs, ids = jax.jit(planner.choose)(jnp.asarray(pred), jnp.asarray(obs))
    for i in range(2):
        np.testing.assert_allclose(curves[i], _decode(pred[i], obs[i]), atol=1e-6)
        geometric, _, _ = _cost(pred[i], obs[i], np.inf)
        estimated = geometric + np.logaddexp(0, pred[i, :, 10])
        np.testing.assert_allclose(costs[i], estimated, atol=2e-6, rtol=2e-6)
    assert jnp.all(costs.min(-1) < costs[jnp.arange(2), ids])
    np.testing.assert_array_equal(ids, [7, 10])


def _huber(x):
    return np.where(np.abs(x) <= 1, x**2 / 2, np.abs(x) - 0.5)


def _cost(raw, obs, wall_distance):
    """One wide wall at +world y. Body x points along +world y."""
    curves = _decode(raw, obs)
    # All samples stay short of the far face. The front plane gives signed distance.
    points = planner.POINTS @ curves
    gap = wall_distance - points[..., 0] - world.RADIUS
    collision = np.exp((planner.MARGIN - gap) / planner.DECAY).mean(-1)
    smooth = planner.JERK_WEIGHT * ((planner.JERK @ curves) ** 2).sum((-2, -1))
    delta = curves[:, 3]
    length = np.linalg.norm(obs[2])
    axis = obs[2] / length
    perp = np.linalg.norm(np.cross(delta, axis), axis=-1)
    goal = planner.GOAL_WEIGHT * (_huber(length - delta @ axis) + 0.5 * perp)
    return smooth + goal + collision, collision, gap.min(-1) > 0


def test_world_frame_cost_labels_and_detached_risk_gradient():
    rng = np.random.default_rng(4231)
    raw = rng.uniform(-0.23, 0.23, (15, 11))
    obs = np.array([[1.2, -0.2, 0.1], [0.35, 0.05, 0], [3.8, -0.5, 0.3]])
    pos = jnp.array([[2.0, 3.0, 4.0]])
    rot = jnp.array([[[0.0, -1, 0], [1, 0, 0], [0, 0, 1]]])
    evaluate = jax.jit(jax.value_and_grad(planner.objective, has_aux=True))
    for distance, count in [(1.7, 0), (2.05, 3), (2.7, 14), (3.5, 15)]:
        box = jnp.array([[[2.0, 3 + distance + 5, 4.0, 10, 5, 10, 0, 0, 0]]])
        (value, metrics), grad = evaluate(
            jnp.asarray(raw[None]), jnp.asarray(obs[None]), box, pos, rot
        )
        total, collision, safe = _cost(raw, obs, distance)
        assert safe.sum() == count
        best = np.argsort(total)
        labels = np.zeros(15)
        labels[best[safe[best]][:8]] = 1
        logits, risk = raw[:, 9], raw[:, 10]
        bce = np.logaddexp(0, logits) - labels * logits
        error = np.logaddexp(0, risk) - collision
        np.testing.assert_allclose(value, np.mean(total + bce + _huber(error)), rtol=2e-5)
        np.testing.assert_allclose(metrics["collision"], collision.mean(), rtol=2e-5)
        np.testing.assert_allclose(
            15 * grad[0, :, 9], 1 / (1 + np.exp(-logits)) - labels, atol=1e-6
        )
        expected = np.clip(error, -1, 1) / (1 + np.exp(-risk))
        np.testing.assert_allclose(15 * grad[0, :, 10], expected, atol=2e-5)
        # Score labels and the target of the risk regressor are held fixed in backprop.
        # Only the mean physical cost contributes a gradient to the nine endpoint fields.
        for axis in range(9):
            shift = np.zeros_like(raw)
            shift[:, axis] = 1e-5
            plus = _cost(raw + shift, obs, distance)[0]
            minus = _cost(raw - shift, obs, distance)[0]
            slope = (plus - minus) / 2e-5
            np.testing.assert_allclose(15 * grad[0, :, axis], slope, atol=3e-5, rtol=3e-5)
