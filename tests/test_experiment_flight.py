from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiment.control import START, control
from experiment.parity import forward
from experiment.play import adapt
from experiment.search import HIGH, LOW, SCALE, update


def frames():
    x = np.zeros((8, 3, 45), np.float32)
    x[..., 3:12] = x[..., 18:27] = x[..., 36:45] = np.eye(3).flatten()
    x[..., 12:15] = np.eye(3)
    x[..., 15:18] = [[0.27, 0.71, 0.96], [0.27, -0.71, 0.96], [-0.76, 0, 0.96]]
    return x


def test_local_policy_no_cross_talk():
    local = frames()
    params = np.array(START)
    a = control(np, local, params)
    local[:, 0, :3] = 4.0
    b = control(np, local, params)
    np.testing.assert_array_equal(a[:, 1:], b[:, 1:])
    assert not np.allclose(a[:, 0], b[:, 0])
    np.testing.assert_allclose(
        jax.jit(lambda x: control(jnp, x, jnp.asarray(params)))(local), b, atol=1e-6
    )


def test_with_rotation_and_population():
    x = frames()
    x[:, 1, 36:45] = np.diag([-1.0, -1.0, 1.0]).flatten()
    w = np.random.default_rng(53).uniform(LOW, HIGH, size=(8, 1, 12))
    a = control(np, x, w)
    np.testing.assert_allclose(
        a, np.stack([control(np, o, theta[0]) for o, theta in zip(x, w, strict=True)])
    )
    assert np.isfinite(a).all() and np.abs(a).max() <= 5
    np.testing.assert_array_equal(a[..., 3:], np.zeros((8, 3, 2)))


def test_elites():
    p = np.tile(START, (32, 1))
    p[-8:] = HIGH
    next_mean, std = update(p, np.arange(len(p)), np.array(START), SCALE)
    np.testing.assert_allclose(next_mean, 0.25 * np.array(START) + 0.75 * HIGH)
    assert np.all(std > 0)


def test_actor_scaling_and_output():
    params = [jnp.zeros(4), jnp.ones(4), jnp.eye(4), jnp.zeros(4), jnp.eye(4), jnp.zeros(4)]
    result = forward(params, jnp.array([-10.0, -1.0, 0.0, 9.0]))
    np.testing.assert_allclose(
        result, np.array([np.expm1(-5.0), np.expm1(-1.0), 0.0, 5.0]), atol=1e-6
    )


def test_unrecognized_script(tmp_path):
    s = tmp_path / "play.py"
    s.write_text("raise AssertionError")
    with pytest.raises(ValueError, match="version"):
        adapt(s)
    source = Path("outputs/upstream/scripts/skrl/play.py")
    if source.exists():
        compile(adapt(source), str(source), "exec")


def test_wrapper_seed():
    from experiment.play import Audit

    class Environment:
        _seed = 0

        def reset(self):
            return self._seed

    audit = Audit()
    audit.seed = 86214
    audit.search = False
    assert audit.reset(Environment()) == 86214
    assert audit.cached_seed == 0
    audit.search = True
    assert audit.reset(Environment()) == 0


def test_integral_delay_limit_and_saturation():
    from experiment.control import trim

    initial = np.zeros((3, 1, 3), np.float32)
    t = np.arange(199, 202).reshape(3, 1, 1)
    error = np.ones_like(initial)
    command = np.zeros((3, 1, 5), np.float32)
    command[..., 1] = 4.999
    command[..., 2] = -3.998
    error[..., 2] = -1
    error[-1] *= 200
    bias, actions = trim(np, initial, t, error, command, 1.0)
    jax_out = jax.jit(lambda state, age, err, u: trim(jnp, state, age, err, u, 1.0))(
        initial, t, error, command
    )
    np.testing.assert_allclose(jax_out[0], bias)
    np.testing.assert_allclose(jax_out[1], actions)
    np.testing.assert_array_equal(actions[0], command[0])
    np.testing.assert_allclose(actions[1, 0], [0.01, 5, -4, 0, 0])
    np.testing.assert_allclose(bias[-1, 0], [1.25, 1.25, -1.25])
