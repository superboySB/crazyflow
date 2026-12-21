"""Check branch identity, paired deployment and scene-resampled confidence intervals."""

from pathlib import Path

import numpy as np
import pytest

from scripts.summarize_tof_forks import CORE, metrics, pooled


def test_second_seed_keeps_paired_rooms():
    first = {"A": {**dict.fromkeys(CORE, "RC"), "blocked": "01"}}
    second = {"A": {**dict.fromkeys(CORE, "RT"), "blocked": "01", "jepa": "RR"}}
    combined = pooled(first, second)
    assert combined["A"]["blocked"] == "0101"
    report = metrics(combined)
    assert report["blocked"]["policies"]["jepa"]["all"] == [1, 1, 0]
    assert report["all"]["paired"]["jepa minus bc"]["delta_pp"] == [25, 0, -25]


def test_flight_carries_only_first_behavior_interval():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    from scripts.tof_fork_flight import branching

    def advance(state, command, height):
        target = state + jnp.array([*command, height])
        return target, jnp.linspace(state, target, 126)[1:]

    with jax.default_device(jax.devices("cpu")[0]):
        actions = jnp.arange(2 * 12 * 3).reshape(2, 12, 3).astype(jnp.float32) / 100
        carry, paths = branching(advance)(jnp.zeros((2, 4)), actions, jnp.ones(2))
        assert paths.shape == (2, 12, 5, 5, 4)
        np.testing.assert_allclose(carry, paths[:, -1, 0, -1])
        np.testing.assert_allclose(paths[:, :, 0, -1, :3], actions)
        np.testing.assert_allclose(paths[:, :, -1, -1, :2], actions[:, :, :2] * 5, atol=1e-6)
        np.testing.assert_allclose(paths[:, :, -1, -1, 2], actions[:, :, 2] * 3.4, atol=1e-6)


def test_same_actuation_and_steps_for_the_two_published_planners():
    torch = pytest.importorskip("torch")
    from scale_nav.tof_transition import TransitionPlanner

    paths = [Path("assets/tof") / f"{arm}-paired.pt" for arm in ("transition", "supervised")]
    a, b = [torch.load(p, weights_only=True, map_location="cpu") for p in paths]
    assert a["settings"] == b["settings"]
    assert a["bypass"] == b["bypass"]
    assert a["horizon"] == [0.0, 12.0] and "horizon" not in b
    assert not a["config"]["supervised"] and b["config"]["supervised"]
    assert dict(a["config"], supervised=True) == b["config"]
    assert a["step"] == b["step"] == 6000
    assert a["fork_training"]["steps"] == b["fork_training"]["steps"] == 3000
    assert a["fork_training"]["data"] == b["fork_training"]["data"]
    for path in paths:
        planner = TransitionPlanner(path)
        ranges = np.ones((4, 8, 8), np.float32)
        point = np.array([2.5, 0.5], np.float32)
        base = np.array([0.14, 0.01, 0.02], np.float32)
        prev = np.zeros_like(base)
        cmd = planner(ranges, point, base, prev)
        assert cmd.shape == (3,) and np.isfinite(cmd).all()
        np.testing.assert_allclose(planner(ranges * 4, point, base, prev), base)
