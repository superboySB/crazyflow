"""Training data, initialization and configuration checks."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml

from crazyflow.yopo import collect, planner, train, world


def test_epoch_split_and_budget():
    cfg = yaml.safe_load(Path("config/yopo-epoch50.yaml").read_text())
    training, validation = train.epoch_split(10, 10000, cfg["batch_size"])
    assert validation.shape == (625, 16)
    assert len(training) // cfg["batch_size"] == cfg["validate_every"] == 5625
    assert len(training) * cfg["epochs"] == 4_500_000
    np.testing.assert_array_equal(np.sort(np.r_[training, validation.ravel()]), np.arange(100000))
    np.testing.assert_array_equal(np.bincount(validation.ravel() // 10000), [1000] * 10)
    with pytest.raises(ValueError, match="90/10"):
        train.epoch_split(3, 81, 16)


def test_launch_states_preserve_heading_tilt_and_other_samples():
    rot = world.rotation(jnp.broadcast_to(jnp.array([0.1, -0.2, 1.2]), (32, 3)))
    obs = planner.sample_obs(jax.random.key(7), rot)
    key = jax.random.key(29)
    updated = jax.jit(train.launch_samples, static_argnums=3)(obs, rot, key, 0.25)
    assert np.all(updated[:4, :6] == 0)
    expected = 10 * np.array([np.cos(1.2), np.sin(1.2), 0.0])
    goal_world = np.einsum("bij,bj->bi", rot[:4], updated[:4, 6:])
    np.testing.assert_allclose(goal_world, np.tile(expected, (4, 1)), atol=2e-6)
    ratios = updated[4:8, :6] / obs[4:8, :6]
    assert np.all((ratios >= 0.05) & (ratios <= 0.45))
    np.testing.assert_array_equal(updated[4:, 6:], obs[4:, 6:])
    np.testing.assert_array_equal(updated[8:], obs[8:])
    np.testing.assert_array_equal(train.launch_samples(obs, rot, key, 0), obs)


def test_reject_non_finite_shard(tmp_path, monkeypatch):
    monkeypatch.setattr(world, "GRID", (22, 20, 20))
    data = dict(
        depth=np.zeros((1, 96, 160), np.uint16),
        pos=np.array([[0.0, 2.0, 3.0]], np.float32),
        rot=np.eye(3, dtype=np.float32)[None],
        esdf=np.ones((11, 10, 41), np.float32),
    )
    path = tmp_path / "forest-000.npz"
    np.savez(path, **data)
    for actual, expected in zip(collect.read_shard(path, 1), data.values(), strict=True):
        np.testing.assert_array_equal(actual, expected)
    data["esdf"][0, 0, 0] = np.nan
    np.savez(path, **data)
    with pytest.raises(ValueError, match="esdf"):
        collect.read_shard(path, 1)


def test_no_vehicle_parameter_in_training():
    for path in Path("config").glob("yopo*.yaml"):
        cfg = yaml.safe_load(path.read_text())
        assert set(cfg) <= {
            "seed",
            "updates",
            "epochs",
            "accel_weight",
            "learning_rate",
            "batch_size",
            "perp_weight",
            "log_every",
            "save_every",
            "validate_every",
            "launch_fraction",
        }
    assert world.ARM == 0.26 and world.PROP == 0.062
    assert world.RADIUS == pytest.approx(0.322)
    assert planner.D0 == 1.2 and planner.DECAY == 0.6
