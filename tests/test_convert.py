"""Regression checks for the delayed rate targets and RGB teacher conversion."""

import hashlib
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from zuanfeng import convert, task, train
from zuanfeng import physics as ph
from zuanfeng import policy as net


@pytest.fixture
def teacher_path(tmp_path: Path) -> Path:
    """Build a deterministic 30° RGB teacher independent of the deployed controller."""
    params = net.init_rate(jax.random.key(302))
    params["out_w"] = params.pop("rate_w")
    # Nonzero biases catch accidental rescaling alongside the output weights.
    params["out_b"] = params.pop("rate_b").at[:3].set(jnp.array([0.04, -0.03, 0.02]))
    path = tmp_path / "attitude.npz"
    net.save(path, params)
    return path


def test_initialization_only_rescales_roll_and_pitch_weights(teacher_path: Path) -> None:
    teacher = net.load_policy(teacher_path)
    initial = convert.initialize(teacher)
    assert net.is_rate(initial)
    assert set(initial) == (set(teacher) - {"out_w", "out_b"}) | {"rate_w", "rate_b"}
    for k in set(teacher) & set(initial):
        np.testing.assert_array_equal(teacher[k], initial[k])
    np.testing.assert_array_equal(initial["rate_w"][:, :2], 0.5 * teacher["out_w"][:, :2])
    np.testing.assert_array_equal(initial["rate_w"][:, 2:], teacher["out_w"][:, 2:])
    np.testing.assert_array_equal(initial["rate_b"], teacher["out_b"])
    with pytest.raises(ValueError, match="attitude"):
        convert.initialize(initial)


def test_label_windows_use_pre_tick_states_across_decisions() -> None:
    # The post-tick state at index j contains the angular velocity at time (j+1) H.
    ticks = np.zeros((task.N, ph.TICKS, 1, 17), np.float32)
    ticks[..., 6] = 1
    tick = np.arange(1, task.N * ph.TICKS + 1).reshape(task.N, ph.TICKS, 1)
    ticks[..., 10] = tick * 0.012
    ticks[..., 11] = tick * -0.009
    commands = np.tile(np.array([0.10, -0.05, 0.37, 0.61], np.float32), (task.N, 1, 1))
    commands[1, 0, 0] = 0.52
    commands[-1] = np.nan
    actual = convert.rate_targets(jnp.asarray(commands), jnp.asarray(ticks))
    # Decision zero acts at pre-tick times 4,5,6,7,8,9. Decision one starts at 10.
    center = np.arange(task.N - 1) * 6 + 6.5
    expected = commands[:-1, 0].copy()
    expected[:, 0] = 20 * expected[:, 0] - 0.5 * 0.012 * center
    expected[:, 1] = 20 * expected[:, 1] + 0.5 * 0.009 * center
    target = np.clip((expected - np.asarray(net.OFFSET)) / np.asarray(net.RATE_SCALE), -1, 1)
    assert actual.shape == (task.N - 1, 1, 4)
    np.testing.assert_allclose(actual[:, 0], target, atol=1e-6)
    assert float(actual[1, 0, 0]) == 1.0


def test_student_rolls_its_own_actions_even_when_labels_change(teacher_path: Path) -> None:
    params = convert.initialize(net.load_policy(teacher_path))
    k1, k2 = jax.random.split(jax.random.key(74))
    f = jax.random.normal(k1, (task.N - 1, 2, 8)) * 0.3
    rp = jax.random.normal(k2, (task.N - 1, 2, 2)) * 0.1

    # Independently unroll the public inference API. No labels enter this loop.
    def predict(carry: tuple, inputs: tuple) -> tuple:
        prev, history = carry
        image, attitude = inputs
        u, h = net.visual_step(params, image, attitude, prev, history)
        return (u, h), (u - net.OFFSET) / net.RATE_SCALE

    start = jnp.broadcast_to(ph.NEUTRAL, (2, 4)), net.empty_history(params, 2)
    mu = jax.lax.scan(predict, start, (f, rp))[1]
    for target in (mu, -mu, jnp.zeros_like(mu).at[21:].set(1.0)):
        error = ((mu - target) ** 2 * jnp.array([1.0, 1.0, 0.35, 2.0])).mean(-1)
        expected = (error.at[21:].multiply(0.05)).mean()
        actual = convert.student_loss(params, (f, rp, target))
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=2e-7)


def test_online_conversion_exports_ranked_rate_weights_and_events(
    tmp_path: Path, teacher_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dest = tmp_path / "rate"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "convert",
            "--init",
            str(teacher_path),
            "--steps",
            "2",
            "--interval",
            "1",
            "--batch",
            "2",
            "--output",
            str(dest),
        ],
    )
    convert.main()
    config = json.loads((dest / "config.json").read_text())
    assert config["seed"] == 302 and config["val_batch"] == 512
    assert config["init_hash"] == hashlib.sha256(teacher_path.read_bytes()).hexdigest()
    lines = (dest / "curve.jsonl").read_text().splitlines()
    rows = list(map(json.loads, lines))
    assert [r["step"] for r in rows] == [1, 2]
    assert [r["samples"] for r in rows] == [2 * (task.N - 1), 4 * (task.N - 1)]
    for row in rows:
        stats = np.array([row[k] for k in train.FIELDS], np.float32)
        expected = stats[0] + 0.2 * stats[2] + 0.0005 * stats[5] - 0.00005 * stats[7]
        assert row["score"] == float(expected)
        assert row["loss"] == row["update"][0] and np.isfinite(row["loss"])
    best = max(rows, key=lambda r: r["score"])
    assert best == json.loads((dest / "best.json").read_text())
    for file in ("best.npz", "last.npz"):
        actor = net.load_policy(dest / file)
        assert net.is_rate(actor) and all(np.isfinite(v).all() for v in actor.values())
    events = EventAccumulator(str(dest / "tensorboard")).Reload()
    assert [v.step for v in events.Scalars("train/loss")] == [1, 2]
    np.testing.assert_allclose(
        [v.value for v in events.Scalars("train/loss")], [row["loss"] for row in rows], atol=1e-7
    )
    assert "validation/score" in events.Tags()["scalars"]
