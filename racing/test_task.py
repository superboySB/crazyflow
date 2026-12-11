"""Tests for shared MDP semantics, coordinate conventions and differentiability."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial.transform import Rotation

from racing.config import Config
from racing.reference import prepare_reference
from racing.rotations import quat_mul, quat_to_mat, quat_to_rotvec, rotvec_to_quat, so3_exp, so3_log
from racing.task import RacingTask


class ToyPhysics:
    """An explicit deterministic transition exposes reset/target mistakes."""

    mass = 0.0434
    max_thrust = 0.8
    hover_rpm = 10000.0

    def __init__(self, displacement=0.0):
        self.displacement = displacement

    def rpm_for_thrust(self, thrust):
        return jnp.broadcast_to(
            jnp.sqrt(jnp.maximum(thrust, 0) / (0.0434 * 9.81))[..., None] * self.hover_rpm,
            thrust.shape + (4,),
        )

    def step(self, x, u):
        return x.at[..., 0].add(self.displacement)


def reference(n=32):
    return {
        "p": jnp.broadcast_to(jnp.array([0.0, 0.0, 1.0]), (n, 3)),
        "q": jnp.broadcast_to(jnp.array([0.0, 0.0, 0.0, 1.0]), (n, 4)),
        "v": jnp.zeros((n, 3)),
        "w": jnp.zeros((n, 3)),
        "a": jnp.zeros((n, 3)),
        "u": jnp.broadcast_to(jnp.array([0.0434 * 9.81, 0.0, 0.0, 0.0]), (n, 4)),
    }


def test_exact_input_layout_and_feedforward():
    task = RacingTask(Config(), reference(), ToyPhysics())
    state = task.initial(jax.random.key(0), 2, random_phase=False, perturb=False)
    features = task.features(state.x, state.f, state.prev_a)
    assert features.shape == (2, 77)
    np.testing.assert_allclose(features[0, :13], [0, 0, 1] + [0] * 10)
    # First two columns flattened row-major, then reference velocity.
    goal = [0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0]
    np.testing.assert_allclose(features[0, 13:73], goal * 5)
    np.testing.assert_allclose(features[0, 73:], 1)
    np.testing.assert_allclose(task.setpoint(jnp.zeros((2, 4)), state.f), task.ref["u"][:2])
    np.testing.assert_allclose(task.reward(state.x, state.f, state.prev_a, state.prev_a), 0.0375)
    np.testing.assert_allclose(
        task.setpoint(jnp.ones((2, 4)) * 100, state.f), [[0.8, 20, 20, 20]] * 2
    )


def test_features_invariant_to_world_translation_and_heading():
    ref = reference()
    task = RacingTask(Config(), ref, ToyPhysics())
    state = task.initial(jax.random.key(1), 4, random_phase=False, perturb=True)
    yaw = rotvec_to_quat(jnp.array([0.0, 0.0, 0.7]))
    rot = quat_to_mat(yaw)
    shift = jnp.array([7.0, -3.0, 2.0])
    moved = dict(ref)
    moved["p"] = jnp.einsum("ij,nj->ni", rot, ref["p"]) + shift
    moved["q"] = quat_mul(yaw, ref["q"])
    moved["v"] = jnp.einsum("ij,nj->ni", rot, ref["v"])
    x = state.x.at[:, :3].set(jnp.einsum("ij,nj->ni", rot, state.x[:, :3]) + shift)
    x = x.at[:, 3:7].set(quat_mul(yaw, state.x[:, 3:7]))
    x = x.at[:, 7:10].set(jnp.einsum("ij,nj->ni", rot, state.x[:, 7:10]))
    np.testing.assert_allclose(
        task.features(state.x, state.f, state.prev_a),
        RacingTask(Config(), moved, ToyPhysics()).features(x, state.f, state.prev_a),
        atol=2e-6,
    )


def test_terminal_next_state_preserved_before_reset():
    task = RacingTask(Config(), reference(), ToyPhysics(displacement=2.0))
    state = task.initial(jax.random.key(2), 3, random_phase=False, perturb=False)
    after, transition = task.step(state, state.prev_a, jax.random.key(3))
    assert bool(jnp.all(transition.terminated))
    assert not bool(jnp.any(transition.truncated))
    np.testing.assert_allclose(transition.x1[:, 0], 2.0)
    np.testing.assert_array_equal(transition.f1, 1)
    np.testing.assert_array_equal(after.age, 0)
    assert bool(jnp.all(jnp.abs(after.x[:, 0]) < 1.0))
    np.testing.assert_array_equal(after.prev_a, 0.0)


def test_time_limit_is_truncation_not_termination():
    task = RacingTask(replace(Config(), episode_steps=1), reference(), ToyPhysics())
    state = task.initial(jax.random.key(4), 2, random_phase=False, perturb=False)
    _, transition = task.step(state, state.prev_a, jax.random.key(5))
    assert bool(jnp.all(transition.truncated))
    assert not bool(jnp.any(transition.terminated))
    np.testing.assert_allclose(transition.x1, state.x)


def test_zero_rotation_and_perfect_tracking_gradients_are_finite():
    zero = jnp.zeros(3)
    np.testing.assert_allclose(
        jax.jacfwd(lambda v: quat_to_rotvec(rotvec_to_quat(v)))(zero), np.eye(3), atol=1e-6
    )
    np.testing.assert_allclose(
        jax.jacfwd(lambda v: so3_log(so3_exp(v)))(zero), np.eye(3), atol=1e-6
    )
    task = RacingTask(Config(), reference(), ToyPhysics())
    state = task.initial(jax.random.key(6), 1, random_phase=False, perturb=False)
    gradient = jax.grad(lambda x: task.reward(x, state.f, state.prev_a, state.prev_a).sum())(
        state.x
    )
    assert bool(jnp.all(jnp.isfinite(gradient)))
    np.testing.assert_allclose(gradient, 0, atol=1e-7)


def test_preprocessing_reconstructs_small_drone_reference(tmp_path):
    # An already airborne synthetic path with a changing heading exercises the
    # raw wxyz -> adapted xyzw conversion, retiming and force reconstruction.
    t = np.arange(0, 3.0, 1 / 275)
    p = np.stack((0.4 * np.cos(t), 0.4 * np.sin(t), 1 + 0.05 * np.sin(t)), -1)
    q = Rotation.from_euler("z", (0.2 * t)[:, None]).as_quat()[:, [3, 0, 1, 2]]
    source = tmp_path / "source.npz"
    np.savez(source, t=t, p=p, quat=q)
    arrays, metadata = prepare_reference(source)
    np.testing.assert_allclose(arrays["p"][0], [0.0, 0.0, 1.0], atol=1e-6)
    assert metadata["feasibility"]["collective_and_rate_bounds_pass"]
    assert metadata["feasibility"]["native_allocation_bounds_pass"]
    assert metadata["feasibility"]["native_p_rate_offset_and_pwm_bounds_pass"]
    assert metadata["feasibility"]["maximum_acceleration_residual_m_s2"] < 1e-9
    assert arrays["u"].shape == (len(arrays["p"]), 4)
    assert arrays["q"].shape == (len(arrays["p"]), 4)
    np.testing.assert_allclose(np.linalg.norm(arrays["q"], axis=-1), 1, atol=1e-6)
