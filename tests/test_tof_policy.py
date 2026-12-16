"""Synthetic, CPU-only checks for the local ToF planner and motion labels."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from scale_nav.rollout import LIMITS
from scale_nav.tof_policy import FORMAT, RADIUS, LocalPlanner, ToFPolicy, primitives
from scripts.train_tof_policy import clearance, generate, objective


@pytest.fixture
def checkpoint(tmp_path):
    # Always choose the pure left sidestep, independent of range or history.
    net = ToFPolicy()
    with torch.no_grad():
        net.head[-1].weight.zero_()
        net.head[-1].bias.fill_(-10)
        net.head[-1].bias[4] = 10
    path = tmp_path / "best.pt"
    torch.save({"format": FORMAT, "model": net.state_dict()}, path)
    return path


def test_ablation_modes_and_axes(checkpoint):
    full = LocalPlanner(checkpoint)
    brake = LocalPlanner(checkpoint, "brake")
    net = LocalPlanner(checkpoint, "net")
    empty = np.full((4, 8, 8), 4.0, dtype=np.float32)
    front = empty.copy()
    front[0] = 0.20
    blocked = front.copy()
    blocked[3] = 0.10
    args = ([1, 0], [0.14, 0, 0], [0, 0, 0])
    # Gating in open space, braking on the selected direction only.
    np.testing.assert_allclose(full(empty, *args), args[1])
    np.testing.assert_allclose(full(front, *args), [0, -0.06, -0.15])
    np.testing.assert_allclose(full(blocked, *args), [0, 0, -0.15])
    # The purely neural command ignores both gating and final geometric braking.
    for ranges in (empty, front, blocked):
        np.testing.assert_allclose(net(ranges, *args), [0, -0.06, -0.15])
    slowed = brake(front, *args)
    assert 0 < slowed[0] < 0.05
    np.testing.assert_array_equal(slowed[1:], [0, 0])
    # No retained state. Noncontiguous input views must also work.
    np.testing.assert_allclose(full(empty[:, :, ::-1], *args), args[1])
    for yaw in (0.0, -0.21):
        hold = [0.0, 0.0, yaw]
        np.testing.assert_allclose(full(blocked, [1, 0], hold, args[-1]), hold)


def test_no_network_in_brake_mode(checkpoint, monkeypatch):
    model = LocalPlanner(checkpoint, mode="brake")
    monkeypatch.setattr(model.net, "forward", lambda *args: pytest.fail("unexpected network call"))
    ranges = np.full((4, 8, 8), 4.0, dtype=np.float32)
    for index, delta in enumerate(([0.1, 0], [0, 0.05], [-0.1, 0], [0, -0.05])):
        ranges.fill(4.0)
        ranges[index] = 0.13
        command = model(ranges, delta, [*delta, 0.1], [0] * 3)
        np.testing.assert_allclose(command, [0, 0, 0.1])


def test_rejects_invalid_inputs(checkpoint):
    planner = LocalPlanner(checkpoint)
    with pytest.raises(ValueError, match="mode"):
        LocalPlanner(checkpoint, mode="unknown")
    for bad in (np.zeros(64), np.full((4, 8, 8), np.nan), np.full((4, 8, 8), 4.1)):
        with pytest.raises(ValueError):
            planner(bad, [1, 0], [0] * 3, [0] * 3)
    with pytest.raises(ValueError):
        planner(np.ones((4, 8, 8)), [np.inf, 0], [0] * 3, [0] * 3)
    weights = torch.load(checkpoint, weights_only=True)
    weights["model"]["rays"].neg_()
    torch.save(weights, checkpoint)
    with pytest.raises(ValueError, match="geometry"):
        LocalPlanner(checkpoint)


def test_swept_clearance_between_endpoints():
    # Both endpoints are outside this post. The straight segment crosses it.
    scene = (
        torch.tensor([[[0.0, 1.0]]]),
        torch.tensor([[0.8]]),
        torch.tensor([[[0.4, 0.0]]]),
        torch.tensor([[0.05]]),
    )
    motions = torch.tensor([[[0.8, 0.0, 0.0], [0.0, 0.7, 0.0], [0.0, 0.0, 0.0]]])
    torch.testing.assert_close(clearance(scene, motions), torch.tensor([[-0.05, 0.1, 0.35]]))


def test_training_labels_and_gradients():
    net = ToFPolicy()
    inputs, scene = generate(net, 64, torch.Generator().manual_seed(2894))
    ranges, waypoint, base, previous = inputs
    assert ranges.shape == (64, 4, 8, 8) and ranges.min() > 0 and ranges.max() <= 4
    choices = primitives(base)
    assert choices.shape == (64, 9, 3)
    assert (choices.abs() <= torch.tensor(LIMITS)).all()
    cost, distances, _ = objective(scene, choices, waypoint, base, previous)
    assert (distances.amax(1) >= RADIUS).all()
    loss = torch.nn.functional.cross_entropy(net(*inputs), cost.argmin(1))
    loss.backward()
    for layer in (net.view[0], net.query[0], net.head[-1]):
        assert torch.isfinite(layer.weight.grad).all()
        assert layer.weight.grad.abs().sum() > 0
    torch.testing.assert_close(
        net.command(ranges, waypoint, base, previous, mode="tof"), net.command(*inputs)
    )
