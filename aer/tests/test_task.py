"""Check privileged scoring, split isolation and paired observations without a GPU."""

from unittest.mock import Mock

import numpy as np
import pytest
import torch

from aer.evaluate import HOLD, metrics, run
from aer.task import RADIUS, arrived, contact, sample, sensors


def test_paired_rooms_and_splits() -> None:
    """Only the command and target change within each pair, with fresh rooms across splits."""
    with pytest.raises(ValueError, match="even"):
        sample(3, "train")
    seen = set()
    for split, index in (("train", 0), ("train", 1), ("validation", 0), ("test", 0), ("shift", 0)):
        scene, initial, goal, command = sample(128, split, index, layout="mixed")
        np.testing.assert_array_equal(scene, sample(128, split, index, layout="mixed")[0])
        np.testing.assert_array_equal(scene[::2], scene[1::2])
        np.testing.assert_array_equal(initial[::2], initial[1::2])
        np.testing.assert_array_equal(command[::2] ^ 1, command[1::2])
        assert (command[::2] % 2 == 0).all()
        left = (command % 2 == 0) == (scene[:, 7] == 1)
        np.testing.assert_array_equal(goal[:, 1], np.where(left, scene[:, 3], scene[:, 4]))
        rooms = set(map(tuple, scene[::2]))
        assert len(rooms) == 64 and rooms.isdisjoint(seen)
        seen.update(rooms)
        if split == "train":
            assert command.max() < 12
        elif split == "shift":
            assert set(command) == {12, 13} and (scene[:, 0] >= 5.85).all()
        else:
            assert set(command) == {0, 1}


def test_sensors_exclude_horizontal_position() -> None:
    """Translation does not affect telemetry, and world velocity rotates into the heading frame."""
    state = np.zeros((2, 12), np.float32)
    state[1, :2] = [3, -2]
    state[:, 2:6] = [1.5, 2, 1, 0.5]
    state[:, 8] = np.pi / 2
    prev = np.full((2, 4), 0.2, np.float32)
    obs = sensors(state, prev)
    assert obs.shape == (2, 14)
    np.testing.assert_array_equal(obs[0], obs[1])
    np.testing.assert_array_equal(obs[:, -4:], prev)
    np.testing.assert_allclose(obs[0, :4], [1, -2, 1.5, 0.75], atol=1e-6)


def test_grazing_contact() -> None:
    """At a corner use the sphere's Euclidean clearance, including the cabinet top."""
    scene = sample(2, "test")[0]
    scene[:, 8:13] = [2, 0, 0.3, 0.7, 1.6]
    scene[1, 12] = 0
    points = np.array(
        [
            [2.36, 0.76, 1.66],
            [2.37, 0.77, 1.67],
            [2, 0, 1.6 + RADIUS - 0.001],
            [2, 0, 1.6 + RADIUS + 0.001],
            [0, 0, RADIUS - 0.001],
            [0, 0, RADIUS + 0.001],
        ],
        np.float32,
    )
    hit = contact(scene, np.repeat(points[:, None], 2, axis=1))
    np.testing.assert_array_equal(hit[:, 0], [True, False, True, False, True, False])
    np.testing.assert_array_equal(hit[:, 1], [False, False, False, False, True, False])


def test_arrival_envelope() -> None:
    """A fast crossing, a diagonal miss or excessive altitude error fails the hover criterion."""
    goal = sample(4, "test")[2]
    state = np.zeros((4, 12), np.float32)
    state[:, :3] = goal
    state[0, :3] += [0.3, 0.3, 0.27]
    state[1, :2] += [0.32, 0.32]
    state[2, 2] -= 0.29
    state[3, 3:6] = 0.21
    np.testing.assert_array_equal(arrived(state, goal), [True, False, False, False])


@pytest.mark.parametrize("mode", ["swap", "hide"])
def test_scoring_and_ablation(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    """Input ablations leave the scores for scripted trajectories unchanged."""
    cases = sample(8, "test")
    scene, initial, goal, command = cases
    scene[:, 12] = 0
    scene[4:6, 8:13] = [2, 0, 0.3, 2, 1.5]
    camera = Mock(return_value=torch.zeros(8, 3, 64, 96, dtype=torch.uint8))
    monkeypatch.setattr("aer.evaluate.render", camera)
    vectors = torch.eye(16)
    steps = HOLD + 1
    states = np.zeros((steps, 8, 12), np.float32)
    states[:, :, :3] = goal
    states[:, 2, :3] = goal[3]  # Wrong door.
    states[3, 3, 3] = 0.5  # One excessive speed resets dwell.
    states[:, 7, 2] += 0.3
    logits = torch.ones(steps, 8, 1)
    logits[3, 4] = -1  # Interrupted stop confirmation times out.
    logits[0, 6] = -1  # Delayed confirmation succeeds at the last permitted step.
    policy = Mock(side_effect=[(torch.zeros(8, 1, 4), logit, {}) for logit in logits])
    flight = Mock()
    flight.reset.return_value = initial

    def step(_action: np.ndarray) -> np.ndarray:
        i = flight.step.call_count - 1
        flight.trace = np.repeat(states[i : i + 1, :, :3], 3, axis=0)
        if i == HOLD - 1:
            flight.trace[1, 5] = [2, 0, 1.5]  # Mid-step impact overrides a simultaneous stop.
        return states[i]

    flight.step.side_effect = step
    record = run(flight, policy, vectors, cases, mode, steps)
    _, obs, text = policy.call_args_list[0].args
    torch.testing.assert_close(obs[::2], obs[1::2])
    torch.testing.assert_close(text, vectors[command ^ int(mode == "swap")])
    visible = camera.call_args.args[0][:, 12].numpy()
    np.testing.assert_array_equal(visible, 0 if mode == "hide" else scene[:, 12])
    np.testing.assert_array_equal(record["outcome"], list("SSFFTCSF"))
    np.testing.assert_array_equal(record["length"] - HOLD, [0, 0, 0, 0, 1, 0, 1, 0])
    score = metrics(record)
    assert score["success"] == 3 and score["both"] == 1
    assert score["false_stop"] == 3 and score["opposite"] == 1
    assert score["timeout"] == score["collision"] == score["blocked_collision"] == 1
    assert score["blocked_n"] == 2 and score["blocked_ok"] == 0
