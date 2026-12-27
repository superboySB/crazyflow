import jax
import jax.numpy as j
import numpy as np
import pytest

from experiment.observer import Observer, advance
from experiment.train import batch, init, objective


@pytest.mark.parametrize("augment", [False, True])
def test_causal_gradient(augment):
    w = init(jax.random.key(5))
    seq = batch(jax.random.key(9), 128, augment)
    gradients = jax.grad(lambda w: objective(w, seq)[0])(w)
    assert all(np.isfinite(a).all() for a in gradients)
    assert np.linalg.norm(gradients[-1]) > 0


def test_scan_numpy_matches_jax():
    w = init(jax.random.key(3))
    wn = tuple(np.asarray(x) for x in w)
    state = (np.zeros(3), np.zeros(3))
    step = jax.jit(lambda s, y: advance(j, w, *s, y))
    js = state
    for z in np.random.default_rng(100).normal(size=(60, 3)):
        js = step(js, z)
        state = advance(np, wn, *state, z)
        np.testing.assert_allclose(np.stack(js), np.stack(state), atol=2e-6)


def test_observer_only_sees_previous_command():
    observer = Observer(None)
    p = np.zeros(3)
    np.testing.assert_allclose(observer.predict(0.0, p), p)
    observer.previous = (0.0, p, np.array([1.0, 2.0, 3.0]))
    np.testing.assert_allclose(
        observer.predict(0.02, np.array([1.0, 2.0, 3.5]) * 0.02), [0.0, 0.0, 0.175]
    )
    np.testing.assert_allclose(observer.predict(0.0, p), p)


def test_failure_accounting(tmp_path):
    import json

    from experiment.pairs import parse

    file = tmp_path / "attempts.json"
    file.write_text(json.dumps(dict(steps=[0] * 64, limit=64)))
    result = parse(tmp_path)
    assert result["success"] == result["first"] == 0
    assert result["attempts"] == 64 and result["status"] == "exhausted"
    file.write_text(json.dumps(dict(steps=[0] * 63, limit=64)))
    with pytest.raises(RuntimeError):
        parse(tmp_path)
