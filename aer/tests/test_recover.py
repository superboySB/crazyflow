"""Verify that corrective labels and action history stay aligned in training shards."""

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from aer import recover
from aer.task import STEPS, attitude, sample, sensors, teacher
from aer.train import corpus


@pytest.mark.parametrize("layout", ["wide", "routes"])
def test_corrections(layout: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep safe timeouts, discard mid-tick collisions and ignore early policy stops."""
    cases = sample(4, "train", 1000, layout=layout)
    scene, initial, goal, instruction = cases
    state = initial.copy()
    state[2, :3] = goal[2]
    flight = Mock()
    flight.reset.return_value = initial

    def step(_command: np.ndarray) -> np.ndarray:
        flight.trace = np.repeat(state[None, :, :3], 26, axis=0)
        if flight.step.call_count == 2:
            flight.trace[9, 1, 2] = 0.0
        return state

    flight.step.side_effect = step
    monkeypatch.setattr(recover, "Flight", Mock(return_value=flight))
    image = torch.full((4, 3, 4, 6), 120, dtype=torch.uint8)
    monkeypatch.setattr(recover, "render", Mock(return_value=image))
    net = Mock(return_value=(torch.full((4, 1, 4), 2.0), torch.full((4, 1), 30.0), {}))
    net.deploy.return_value.to.return_value = net
    vectors = torch.eye(16)
    monkeypatch.setattr(recover, "_load", Mock(return_value=(net, 50, vectors, {})))
    recover.generate(
        tmp_path / "fake.pt", tmp_path, layout=layout, batch=4, batches=1, device="cpu", beta=0.15
    )
    assert net.call_count == flight.step.call_count == STEPS
    flight.close.assert_called_once()
    path = tmp_path / "train-1000.npz"
    assert list(tmp_path.iterdir()) == [path]
    room, labels, trajectory = corpus([path], "cpu")
    kept = [0, 2, 3]
    np.testing.assert_array_equal(room.numpy(), scene[kept])
    np.testing.assert_array_equal(labels.numpy(), instruction[kept])
    rows = trajectory.numpy()
    assert rows.shape == (3, STEPS, 35)
    np.testing.assert_array_equal(rows[:, 0, :12], initial[kept])
    np.testing.assert_array_equal(rows[:, 0, 12:16], 0)
    np.testing.assert_array_equal(rows[:, 1, 20], [0, 1, 0])
    truth = teacher(scene, initial, goal, high=layout == "wide")
    executed = 0.85 + 0.15 * truth
    np.testing.assert_array_equal(rows[:, 0, 16:20], truth[kept])
    np.testing.assert_array_equal(rows[:, 1, 12:16], executed[kept])
    np.testing.assert_array_equal(flight.step.call_args_list[0].args[0], attitude(executed))
    rgb, obs, text = net.call_args_list[1].args
    assert not torch.equal(rgb[:, 0], image)
    assert not np.array_equal(obs[:, 0, :10].numpy(), sensors(state, executed)[:, :10])
    np.testing.assert_array_equal(obs[:, 0, 10:].numpy(), executed)
    torch.testing.assert_close(text, vectors[instruction])


def test_empty_output_only(tmp_path: Path) -> None:
    """Refuse occupied paths before loading a policy or starting Crazyflow."""
    sentinel = tmp_path / "train-000.npz"
    sentinel.write_bytes(b"existing data")
    with pytest.raises(FileExistsError):
        recover.generate(tmp_path / "missing.pt", tmp_path)
    assert sentinel.read_bytes() == b"existing data"
    with pytest.raises(ValueError, match="1000"):
        recover.generate(tmp_path / "missing.pt", tmp_path, start_index=0)
