"""Check privileged boundaries, teacher mixing and recurrent distillation."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from zuanfeng import dagger, policy, task
from zuanfeng import physics as ph
from zuanfeng.rollout import rollout


def test_no_teacher_inference_and_reset(tmp_path: Path) -> None:
    student = dagger.init(jax.random.key(15), 16)
    scene = task.sample(jax.random.key(12), 4)
    checkpoint = tmp_path / "policy.npz"
    policy.save(checkpoint, "rgb", student)
    kind, p = policy.load_policy(checkpoint)
    assert kind == "rgb"
    # A bogus teacher reference must never affect the student's flight.
    poisoned = scene._replace(
        ref=jnp.full_like(scene.ref, jnp.nan), ff=jnp.full_like(scene.ff, jnp.nan)
    )
    execute = jax.jit(lambda params, s: rollout(params, s, "rgb").action)
    actual = execute(p, scene)
    np.testing.assert_array_equal(actual, execute(student, poisoned))
    initial = scene.initial.at[:, 7:10].add(0.4)
    next_actions = execute(student, scene._replace(initial=initial))
    np.testing.assert_array_equal(actual[0], next_actions[0])
    assert not np.allclose(actual[1:], next_actions[1:])
    saturated = {**p, "out_b": jnp.full(4, 30.0)}
    np.testing.assert_allclose(execute(saturated, scene)[0, 0], policy.LIMIT, atol=1e-6)
    assert jnp.all(jnp.abs(actual) <= policy.LIMIT) and jnp.all(actual[..., 3] >= 0.0)
    assert not dagger.empty_history(p, 4).any()


def test_teacher_actions_are_labels_even_during_student_rollout() -> None:
    scene = task.sample(jax.random.key(7), 4)
    params = dagger.init(jax.random.key(5), 16)
    _, teacher = policy.load_policy("assets/policies/refine.npz")

    @jax.jit
    def collect(beta: jax.Array) -> tuple:
        obs, target, w = dagger.collect(params, teacher, scene, jax.random.key(3), beta, 0.0, False)
        return obs, target, w

    xp, teacher_label, w = collect(jnp.array(1.0))
    xs, student_label, _ = collect(jnp.array(0.0))
    np.testing.assert_allclose(xp[0], xs[0], atol=1.0e-6)
    np.testing.assert_allclose(teacher_label[0], student_label[0], atol=1.0e-6)
    # The next observation records the action actually executed.
    executed = dagger.OFFSET + teacher_label * dagger.SCALE
    np.testing.assert_allclose(xp[1:, ..., -4:], 3 * (executed[:-1] - ph.NEUTRAL), atol=1.0e-5)
    assert not np.allclose(xs[1:, ..., -4:], xp[1:, ..., -4:])
    assert not np.allclose(teacher_label[1:], student_label[1:])
    assert set(np.unique(w)) == {1.0, 3.0, 4.5, 6.0}


def test_weighted_gaussian_labels_and_gradient() -> None:
    params = dagger.init(jax.random.key(0), 16)
    obs = jax.random.normal(jax.random.key(1), (2, 3, dagger.INPUT))
    targets = jnp.ones((2, 3, 4)) * 0.2
    w = jnp.array([[1.0, 3.0, 4.5], [1.0, 6.0, 3.0]])
    (loss, mae), g = jax.value_and_grad(dagger.objective, has_aux=True)(params, (obs, targets, w))
    assert jnp.isfinite(loss) and jnp.isfinite(mae)
    assert all(np.isfinite(np.asarray(x)).all() for x in g.values())
    assert jnp.linalg.norm(g["gru_w"]) > 0 and jnp.linalg.norm(g["log_std"]) > 0
    # Independent Gaussian NLL at mu=0 and sigma=1 for nonuniform weights.
    zero = jax.tree.map(jnp.zeros_like, params)
    targets = targets.at[1, 1, 0].set(0.8)
    expected = (w[..., None] * (0.5 * targets**2 + 0.5 * np.log(2 * np.pi))).sum() / w.sum()
    np.testing.assert_allclose(dagger.objective(zero, (obs, targets, w))[0], expected, rtol=1.0e-6)
