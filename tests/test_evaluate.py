"""Release checks cover terminal accounting, replay and the controller's public state contract."""

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from cinema import evaluate, flight, infer, policy, scenes


def test_terminal_frame_and_failed_episode_count_once():
    x = np.zeros((9, 17))
    x[:, 6] = x[:, 2] = 1.0
    u = np.zeros((9, 4))
    u[3:] = 99.0
    target = x[:, :3] + np.array([1.0, 0.0, 0.0])
    target[3:, 0] = -1
    gap = np.ones(9)
    gap[3] = -0.01
    row = evaluate.score("track", x, u, target, np.zeros((0, 3)), x, gap)
    assert row["delta_action"] == 0.0
    assert row["fov_lost"] == 1 and row["valid"] == 4 and row["planned"] == 9
    assert row["complete"] == row["passed"] == 0
    assert evaluate.summary([row])["contact_pct"] == 25


@pytest.mark.parametrize("model", ["base61", "track37"])
def test_streaming_inference_and_archive(model, tmp_path):
    s = scenes.batch("track", 4271, 2, 0.2, count=5)
    root = Path("assets/models")
    path = root / model / "actor.npz"
    params = policy.load(path)
    x, u, _ = flight.fly(params, s)
    memory = None
    for i in range(10):
        cmd, memory = infer.command(
            params, x[i, :, :13], s.ref[i], s.target[i], s.obstacles, memory
        )
        np.testing.assert_allclose(cmd, u[i], atol=3e-5)
    assert jnp.array_equal(memory[0], cmd)
    evaluate.simulate(s, "track", 4271, 0, path, save=[1], out=tmp_path)
    assert infer.check(tmp_path / "track-4271-1.npz", root)[0] == 10


def test_scene_number_independent_of_batch():
    for a, b in zip(
        scenes.batch("powerloop", 2108, 4, 3), scenes.batch("powerloop", 2108, 1, 3, offset=3)
    ):
        np.testing.assert_array_equal(a[:, 3:4] if a.shape[0] == 151 else a[3:4], b)
