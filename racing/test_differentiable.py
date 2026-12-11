"""Objective parity, critic gradients, survival and finite-update regression checks."""

from dataclasses import replace
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from .config import Config
from .differentiable import DifferentiableLearner, lambda_returns, survival_weights
from .networks import norm_init
from .ppo import initialize_policy, initialize_value
from .world_model import LearnedDynamics


class ToyPhysics:
    """Smooth transition with an analytically visible thrust-to-position path."""

    def step(self, x, u):
        return x.at[..., 0].add(0.02 * u[..., 0]).at[..., 7].add(0.1 * u[..., 0])


class ToyModel:
    def __init__(self, physics):
        self.physics = physics

    def predict(self, state, x, u):
        return self.physics.step(x, state["gain"] * u)


class ToyTask:
    def __init__(self, n_frames=20, zero_reward=False):
        self.physics, self.n_frames, self.zero_reward = ToyPhysics(), n_frames, zero_reward
        q = jnp.zeros((n_frames, 4)).at[:, 3].set(1.0)
        self.ref = {
            "p": jnp.ones((n_frames, 3)) * jnp.array([0.2, 0.1, 1.0]),
            "q": q,
            "v": jnp.zeros((n_frames, 3)),
            "w": jnp.zeros((n_frames, 3)),
        }

    def features(self, x, f, previous):
        features = jnp.zeros(x.shape[:-1] + (77,))
        return features.at[..., :13].set(x[..., :13]).at[..., 13:17].set(previous)

    def setpoint(self, action, f):
        return action

    def reward(self, x, f, action, previous):
        if self.zero_reward:
            return jnp.zeros(x.shape[:-1])
        error = x[..., :3] - self.ref["p"][f]
        return 0.01 * jnp.exp(-jnp.square(error).sum(-1))

    def soft_done(self, x, f):
        return jnp.where(f >= self.n_frames - 1, 1.0, 0.0)


def setup(method, task=None):
    cfg = replace(
        Config(),
        horizon=3,
        actor_hidden=(),
        critic_hidden=(),
        wm_hidden=(),
        actor_batch=2,
        critic_epochs=2,
        ppo_minibatches=2,
    )
    task = ToyTask() if task is None else task
    model = None if method == "bptt" else ToyModel(task.physics)
    learner = DifferentiableLearner(cfg, task, method, model)
    actor = initialize_policy(cfg, jax.random.key(1))
    value = initialize_value(cfg, jax.random.key(2))
    x = jnp.zeros((2, 17)).at[:, 6].set(1.0).at[:, 2].set(1.0).at[:, 13:17].set(1000.0)
    starts = {"x": x, "f": jnp.zeros(2, jnp.int32), "prev_a": jnp.zeros((2, 4))}
    wm = None if model is None else {"gain": jnp.array(1.0)}
    return learner, actor, value, norm_init(77), wm, starts


def test_lambda_targets_and_zero_survival_have_correct_terminal_semantics():
    reward = jnp.array([[1.0], [2.0], [3.0]])
    done = jnp.array([[0.0], [0.5], [1.0]])
    values = jnp.array([[1.0], [2.0], [3.0], [4.0]])
    np.testing.assert_allclose(
        lambda_returns(reward, done, values, 0.9, 0.8)[:, 0], [3.772, 3.35, 3.0], rtol=1e-6
    )
    before, after = survival_weights(done)
    np.testing.assert_allclose(before[:, 0], [1.0, 1.0, 0.5])
    np.testing.assert_allclose(after[:, 0], [1.0, 0.5, 0.0])
    gradient = jax.grad(lambda d: survival_weights(d)[1].sum())(done)
    assert np.isfinite(np.asarray(gradient)).all()


def test_bptt_and_supertrack_have_identical_objective_and_gradients_for_same_dynamics():
    bptt, actor, value, norm, _, starts = setup("bptt")
    track, _, _, _, wm, _ = setup("supertrack")
    key = jax.random.key(4)

    def objective(learner, state):
        return lambda params: learner.actor_objective(
            params, value.params, norm, state, starts, key
        )[0]

    actual_loss, actual_grad = jax.value_and_grad(objective(bptt, None))(actor.params)
    model_loss, model_grad = jax.value_and_grad(objective(track, wm))(actor.params)
    np.testing.assert_allclose(actual_loss, model_loss, atol=1e-7)
    for actual, model in zip(
        jax.tree.leaves(actual_grad), jax.tree.leaves(model_grad), strict=True
    ):
        np.testing.assert_allclose(actual, model, atol=1e-7)


@pytest.mark.parametrize("method", ("bptt", "supertrack", "supermimic"))
def test_jitted_update_has_finite_actor_gradient_and_correct_query_accounting(method):
    learner, actor, value, norm, wm, starts = setup(method)
    new_actor, new_value, metrics = jax.jit(learner.update)(
        actor, value, norm, wm, starts, jax.random.key(5)
    )
    assert bool(metrics["actor_update_finite"])
    assert float(metrics["actor_grad_norm"]) > 0
    assert all(np.isfinite(np.asarray(v)).all() for v in jax.tree.leaves(new_actor))
    assert float(metrics["differentiated_physics_transitions"]) == (6 if method == "bptt" else 0)
    assert float(metrics["model_imagined_transitions"]) == (0 if method == "bptt" else 6)
    if method != "supermimic":
        for old, new in zip(jax.tree.leaves(value), jax.tree.leaves(new_value), strict=True):
            np.testing.assert_array_equal(old, new)
    else:
        assert float(metrics["value_grad_norm"]) > 0
        assert bool(metrics["value_update_finite"])


def test_supermimic_terminal_critic_backpropagates_through_actual_increment_world_model():
    task = ToyTask(zero_reward=True)
    learner, actor, value, norm, _, starts = setup("supermimic", task)
    model = LearnedDynamics(learner.cfg, SimpleNamespace(), "increment")
    wm = model.init(jax.random.key(6))
    params = jax.tree.map(lambda x: x, wm.params)
    params["params"]["Dense_0"]["kernel"] = params["params"]["Dense_0"]["kernel"].at[13, 0].set(0.1)
    wm = wm.replace(params=params)
    learner.model = model
    value_params = jax.tree.map(jnp.zeros_like, value.params)
    value_params["params"]["Dense_0"]["kernel"] = (
        value_params["params"]["Dense_0"]["kernel"].at[0, 0].set(1.0)
    )

    def objective(params):
        return learner.actor_objective(params, value_params, norm, wm, starts, jax.random.key(7))[0]

    gradients = jax.grad(objective)(actor.params)
    norm_squared = sum(jnp.square(x).sum() for x in jax.tree.leaves(gradients))
    assert np.isfinite(float(norm_squared)) and float(norm_squared) > 1e-6


def test_st_noise_is_applied_to_commands_but_not_previous_deterministic_action():
    track, actor, _, norm, wm, starts = setup("supertrack")
    params = jax.tree.map(jnp.zeros_like, actor.params)
    rows = track.rollout(params, norm, wm, starts, jax.random.key(8))
    np.testing.assert_allclose(rows["action"], 0.0)
    np.testing.assert_allclose(rows["features"][..., 13:17], 0.0)
    assert float(jnp.abs(rows["next_x"][0, :, 0] - starts["x"][:, 0]).sum()) > 0
    mimic, _, _, _, _, _ = setup("supermimic")
    mimic_rows = mimic.rollout(params, norm, wm, starts, jax.random.key(8))
    np.testing.assert_allclose(mimic_rows["next_x"][:, :, 0], 0.0)


def test_terminal_reference_clamps_without_resetting_imagined_rollout():
    learner, actor, value, norm, wm, starts = setup("supermimic", ToyTask(n_frames=2))
    loss, rows = learner.actor_objective(
        actor.params, value.params, norm, wm, starts, jax.random.key(9)
    )
    np.testing.assert_array_equal(rows["f"], 1)
    np.testing.assert_array_equal(rows["soft_done"], 1.0)
    np.testing.assert_allclose(rows["survival"], 0.0)
    np.testing.assert_allclose(loss, -rows["reward"][0].mean(), atol=1e-7)


def test_nonfinite_gradient_preserves_actor_parameters_and_optimizer_state():
    learner, actor, _, _, _, _ = setup("bptt")
    gradients = jax.tree.map(lambda value: jnp.full_like(value, jnp.nan), actor.params)
    result, _, finite = learner._apply_finite(
        actor, gradients, jnp.array(jnp.nan), learner.actor_opt
    )
    assert not bool(finite)
    for old, new in zip(jax.tree.leaves(actor), jax.tree.leaves(result), strict=True):
        np.testing.assert_array_equal(old, new)
