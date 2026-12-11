"""Physical-unit and recurrent-gradient checks for the two learned transitions."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from .rotations import quat_mul, quat_to_mat, rotvec_to_quat
from .world_model import LearnedDynamics


def make_model(kind, hidden=(16, 16)):
    cfg = SimpleNamespace(dt=0.01, substeps=5, wm_hidden=hidden, wm_lr=4e-4)
    model = LearnedDynamics(cfg, SimpleNamespace(), kind)
    return model, model.init(jax.random.key(13))


def initial_state(batch=1):
    x = jnp.zeros((batch, 17), jnp.float32)
    return x.at[:, 6].set(1.0).at[:, 13:17].set(1000.0)


def test_increment_roundtrip_preserves_all_sixteen_physical_channels():
    model, _ = make_model("increment")
    x = initial_state(2).at[:, 3:7].set(rotvec_to_quat(jnp.array([0.2, -0.3, 0.7])))
    increment = jnp.array(
        [
            0.01,
            -0.02,
            0.03,
            0.02,
            -0.03,
            0.01,
            0.4,
            -0.1,
            0.2,
            0.3,
            0.2,
            -0.1,
            10.0,
            -20.0,
            30.0,
            -40.0,
        ]
    )
    x1 = model.decode(x, jnp.broadcast_to(increment, (2, 16)))
    np.testing.assert_allclose(
        model.targets(x, x1), jnp.broadcast_to(increment, (2, 16)), atol=2e-6
    )
    np.testing.assert_allclose(jnp.linalg.norm(x1[:, 3:7], axis=-1), 1.0, atol=1e-6)
    np.testing.assert_allclose(model.errors(x1, x1), 0.0, atol=2e-6)


def test_acceleration_decoder_matches_constant_acceleration_symplectic_substeps():
    model, _ = make_model("acceleration")
    x = initial_state().at[:, 7:10].set(jnp.array([1.0, -0.4, 0.2]))
    x = x.at[:, 3:7].set(rotvec_to_quat(jnp.array([0.0, 0.0, 0.4])))
    x = x.at[:, 10:13].set(jnp.array([0.0, 0.0, 0.3]))
    output = jnp.array([[1.5, -0.8, 0.7, 0.0, 0.0, 2.0, 7.0, -3.0, 8.0, -4.0]])
    predicted = model.decode(x, output)
    world_acceleration = (quat_to_mat(x[:, 3:7]) @ output[:, :3, None])[..., 0]
    p, v = x[:, :3], x[:, 7:10]
    angle = jnp.zeros((1, 3))
    w = x[:, 10:13]
    for _ in range(5):
        v = v + 0.002 * world_acceleration
        p = p + 0.002 * v
        w = w + 0.002 * output[:, 3:6]
        angle = angle + 0.002 * w
    np.testing.assert_allclose(model.pos_coef, 0.006, atol=1e-12)
    np.testing.assert_allclose(predicted[:, :3], p, atol=2e-7)
    np.testing.assert_allclose(predicted[:, 7:10], v, atol=3e-7)
    np.testing.assert_allclose(predicted[:, 10:13], w, atol=3e-7)
    np.testing.assert_allclose(predicted[:, 13:17], x[:, 13:17] + output[:, 6:10], atol=1e-6)
    np.testing.assert_allclose(model.targets(x, predicted), output, atol=5e-6)
    # The test's angular velocity and acceleration share one axis, so these
    # rotations commute and the quaternion's angular increment is exact too.
    np.testing.assert_allclose(model.increments(x, predicted)[:, 3:6], angle, atol=2e-7)


@pytest.mark.parametrize("kind", ("acceleration", "increment"))
def test_model_features_exclude_absolute_position_and_world_heading(kind):
    model, _ = make_model(kind)
    x = initial_state(2).at[:, :3].set(jnp.array([0.4, -1.2, 1.0]))
    x = x.at[:, 3:7].set(rotvec_to_quat(jnp.array([0.2, -0.1, 0.3])))
    x = x.at[:, 7:10].set(jnp.array([1.1, -0.2, 0.4]))
    u = jnp.ones((2, 4))
    shifted = x.at[:, :3].add(jnp.array([100.0, -300.0, 0.0]))
    np.testing.assert_allclose(model.features(x, u), model.features(shifted, u), atol=1e-6)
    heading = rotvec_to_quat(jnp.array([0.0, 0.0, 1.1]))
    heading_matrix = quat_to_mat(heading)
    rotated = x.at[:, :3].set(jnp.einsum("ij,bj->bi", heading_matrix, x[:, :3]))
    rotated = rotated.at[:, 3:7].set(quat_mul(heading, x[:, 3:7]))
    rotated = rotated.at[:, 7:10].set(jnp.einsum("ij,bj->bi", heading_matrix, x[:, 7:10]))
    np.testing.assert_allclose(model.features(x, u), model.features(rotated, u), atol=1e-6)
    features = model.features(x, u)
    np.testing.assert_array_equal(features[:, 9:13], x[:, 13:17])
    np.testing.assert_array_equal(features[:, 13:17], u)
    assert features.shape == (2, 17)


@pytest.mark.parametrize("kind", ("acceleration", "increment"))
def test_command_derivative_reaches_state_after_output_layer_learns(kind):
    model, state = make_model(kind, hidden=())
    # Deliberately install a known linear command -> output connection. The
    # actual initialization is all zero at the final layer; this check isolates
    # the differentiable normalization/decoder path needed by imagined control.
    params = jax.tree.map(lambda value: value, state.params)
    dense = params["params"]["Dense_0"]
    dense["kernel"] = dense["kernel"].at[13, 0].set(2.0)
    state = state.replace(params=params)
    x = initial_state()[0]
    command = jnp.array([0.3, 0.0, 0.0, 0.0])
    derivative = jax.jacrev(lambda u: model.predict(state, x, u))(command)
    assert np.isfinite(np.asarray(derivative)).all()
    expected = 2.0 * model.dt * model.pos_coef if kind == "acceleration" else 2.0
    np.testing.assert_allclose(derivative[0, 0], expected, rtol=1e-6)
    assert float(jnp.linalg.norm(derivative[:, 0])) > 0


@pytest.mark.parametrize("kind", ("acceleration", "increment"))
def test_recurrent_fit_is_finite_and_never_crosses_terminal_reset(kind):
    model, state = make_model(kind, hidden=(8,))
    x = initial_state(2)
    commands = jnp.zeros((2, 4, 4))
    targets = jnp.broadcast_to(x[:, None, :], (2, 4, 17))
    # A terminal transition is still a true physical label and must contribute.
    targets = targets.at[:, 1, 0].set(0.1)
    # The reset and everything after it must have no effect, even if stale
    # replay slots contain non-finite values or a later mask is accidentally 1.
    targets = targets.at[:, 2:, :].set(jnp.nan)
    batch = {"x": x, "u": commands, "x1": targets, "mask": jnp.array([[1, 1, 0, 1]] * 2)}
    loss = model.rollout_loss(state, batch)
    assert np.isfinite(float(loss)) and float(loss) > 0
    zero_terminal = dict(batch, x1=targets.at[:, 1, 0].set(0.0))
    np.testing.assert_allclose(model.rollout_loss(state, zero_terminal), 0.0, atol=1e-8)
    changed_tail = dict(batch, x1=targets.at[:, 2:, :].set(123456.0))
    np.testing.assert_allclose(model.rollout_loss(state, changed_tail), loss, atol=1e-8)
    fitted, metrics = jax.jit(model.fit)(state, batch)
    assert np.isfinite(float(metrics["wm_grad_norm"]))
    assert float(metrics["wm_grad_norm"]) > 0
    assert all(np.isfinite(np.asarray(leaf)).all() for leaf in jax.tree.leaves(fitted.params))


def test_normalizers_observe_only_supplied_real_transition_units():
    x = initial_state(4)
    u = jnp.ones((4, 4))
    x1 = x.at[:, 7:10].add(jnp.array([0.01, 0.02, 0.03]))
    x1 = x1.at[:, 13:17].add(jnp.array([1.0, 2.0, 3.0, 4.0]))
    acceleration, accel_state = make_model("acceleration")
    increment, increment_state = make_model("increment")
    accel_state = acceleration.update_stats(accel_state, x, u, x1)
    increment_state = increment.update_stats(increment_state, x, u, x1)
    np.testing.assert_allclose(accel_state.out_norm.mean[:3], [1.0, 2.0, 3.0], rtol=1e-6)
    np.testing.assert_allclose(accel_state.out_norm.mean[6:], [1.0, 2.0, 3.0, 4.0])
    np.testing.assert_allclose(accel_state.err_norm.mean, increment_state.err_norm.mean, atol=1e-8)
    np.testing.assert_allclose(accel_state.err_norm.var, increment_state.err_norm.var, atol=1e-8)
    np.testing.assert_array_equal(accel_state.err_norm.min_std, acceleration.error_floor)
    assert float(accel_state.in_norm.count) == 4
