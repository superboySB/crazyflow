"""CPU checks for synthesis, inertia, control units and the stateless planner API."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from scale_nav.rollout import LIMITS
from scale_nav.tof_foundation import FORMAT, FoundationNet, FoundationPlanner, motions
from scripts.train_tof_foundation import Simulator, rollout, rotate, teacher_cost, track


def test_tracker_rotation_and_commands():
    points = torch.tensor([[2.0, 0.0], [0.0, 2.0], [0.0, -2.0], [0.0, 0.0]])
    base = track(points)
    torch.testing.assert_close(base[0], torch.tensor([0.14, 0.0, 0.0]))
    assert base[1, 1] > 0 and base[1, 2] > 0
    torch.testing.assert_close(base[1], base[2] * torch.tensor([1, -1, -1]))
    rotated = rotate(points, torch.full((4,), np.pi / 2))
    torch.testing.assert_close(rotated[0], points[1])
    options = motions(base[:3])
    assert options.shape == (3, 11, 3)
    assert (options.abs() <= torch.tensor(LIMITS)).all()
    assert (options[:, :, :2].norm(dim=-1) > 0.02).all()
    torch.testing.assert_close(options[:, 0], base[:3])


def test_planner_cpu_and_reset_free(tmp_path):
    net = FoundationNet()
    with torch.no_grad():
        net.head[-1].weight.zero_()
        net.head[-1].bias.zero_()
        net.head[-1].bias[4] = 20.0
    path = tmp_path / "best.pt"
    torch.save({"format": FORMAT, "model": net.state_dict()}, path)
    planner = FoundationPlanner(path)
    clear = np.full((4, 8, 8), 4, dtype=np.float32)
    blocked = clear.copy()
    blocked[0] = 0.4
    args = ([2.0, 0.0], [0.14, 0.0, 0.0], [0.0, 0.0, 0.0])
    expected = planner(blocked, *args)
    assert expected.shape == (3,) and expected[1] < -0.06 and expected[2] < 0
    np.testing.assert_allclose(planner(clear, *args), args[1])
    np.testing.assert_allclose(planner(blocked, args[0], [0.0, 0.0, 0.1], args[2]), [0.0, 0.0, 0.1])
    np.testing.assert_allclose(planner(blocked[:, :, ::-1], *args), expected)
    for bad in (np.zeros((8, 8)), np.full_like(clear, -1), np.full_like(clear, np.nan)):
        with pytest.raises(ValueError):
            planner(bad, *args)
    with pytest.raises(ValueError):
        planner(clear, [1, float("inf")], args[1], args[2])


def test_analytic_training_and_inertia():
    sim = Simulator(64, "cpu", 313)
    inputs, geometry = sim.sample()
    ranges, point, base, prev = inputs
    assert ranges.shape == (64, 4, 8, 8) and ranges.min() > 0 and ranges.max() <= 4
    torch.testing.assert_close(ranges * 50, (ranges * 50).round())
    cost = teacher_cost(geometry, point, base, prev, 0.1)
    assert cost.shape == (64, 11) and torch.isfinite(cost).all()
    assert not torch.allclose(
        cost, teacher_cost(geometry, point, base, torch.zeros_like(prev), 0.1)
    )
    net = FoundationNet()
    loss = torch.nn.functional.cross_entropy(net(*inputs), cost.argmin(1))
    loss.backward()
    for layer in (net.view[0], net.state[0], net.head[-1]):
        assert torch.isfinite(layer.weight.grad).all() and layer.weight.grad.abs().sum() > 0


def test_no_oracle_inputs_or_stopping_reward():
    def hold(ranges, point, base, previous):
        assert ranges.shape == (32, 4, 8, 8) and point.shape == (32, 2)
        assert base.shape == previous.shape == (32, 3)
        return torch.zeros_like(base)

    stationary = rollout(hold, 32, "cpu", 92, steps=24)
    assert stationary["timeouts"] == 32 and stationary["success"] == 0
    moving = rollout(None, 32, "cpu", 92, steps=24)
    assert moving == rollout(None, 32, "cpu", 92, steps=24)
    assert moving["success"] + moving["timeouts"] + moving["collisions"] == 32
    assert moving["score"] > stationary["score"]
