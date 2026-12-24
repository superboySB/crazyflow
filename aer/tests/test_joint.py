"""Regression checks for two-route task selection and lightweight training."""

from pathlib import Path

import numpy as np
import pytest
import torch

from aer.model import Model
from aer.task import arrived, contact, sample, teacher
from aer.train import corpus, stack_rooms, stop_labels


def test_mirrored_cabinet() -> None:
    """Move only cabinet B, leaving room, goal and cabinet A unchanged."""
    a, b, c = (sample(128, "validation", layout=k) for k in ("slalom", "parallel", "routes"))
    for u, v, w in zip(a[1:], b[1:], c[1:], strict=True):
        np.testing.assert_array_equal(u, v)
        np.testing.assert_array_equal(u, w)
    first, second, joined = a[0], b[0], c[0]
    flipped = first.copy()
    flipped[:, 19] *= -1
    np.testing.assert_array_equal(flipped, second)
    mask = np.arange(len(first)) // 2 % 2 == 1
    np.testing.assert_array_equal(joined, np.where(mask[:, None], second, first))
    np.testing.assert_array_equal(teacher(first, a[1], a[2]), teacher(second, b[1], b[2]))
    state = a[1].copy()
    state[:, 0] = first[:, 8] + 0.6
    state[:, 1] = 0
    state[:, 3:] = 0
    assert (teacher(first, state, a[2])[:, 0] * teacher(second, state, b[2])[:, 0] < 0).all()
    inside = np.stack((first[:, 18], first[:, 19], np.ones(len(first))), 1)
    assert contact(first, inside[None]).all()
    assert not contact(second, inside[None]).any()


def test_padding_corpus_and_stop_margin(tmp_path: Path) -> None:
    """Padding is optically and physically empty. A smaller label radius is stricter."""
    from aer.render import render

    room, reset, target, cmd = sample(16, "train", layout="wide")
    second = sample(16, "train", layout="routes")[0]
    both = stack_rooms([room, second])
    assert both.shape == (32, 23)
    np.testing.assert_array_equal(both[:16, :18], room)
    assert (both[:16, 18:] == 0).all()
    rgb = render(torch.from_numpy(room), torch.from_numpy(reset))
    torch.testing.assert_close(
        rgb, render(torch.from_numpy(both[:16]), torch.from_numpy(reset)), atol=0, rtol=0
    )
    trajectory = np.zeros((len(room), 3, 21), np.float32)
    trajectory[..., :3] = target[:, None]
    trajectory[:, 1, 0] += 0.4
    trajectory[:, 2, 3] = 0.32
    normal = stop_labels(room, cmd, trajectory, 1)
    for k in range(3):
        np.testing.assert_array_equal(normal[:, k], arrived(trajectory[:, k], target))
    assert normal.all()
    trajectory[..., 20] = normal
    p = tmp_path / "train.npz"
    np.savez(p, scene=room, trajectory=trajectory, instruction=cmd)
    a = corpus([p], "cpu")[2]
    b = corpus([p], "cpu", 0.78)[2]
    assert (a[..., 20] == 1).all() and (b[:, 0, 20] == 1).all() and (b[:, 1:, 20] == 0).all()
    torch.testing.assert_close(a[..., 21:], b[..., 21:])
    with pytest.raises(ValueError):
        stop_labels(room, cmd, trajectory, 1.01)


def test_micro_preserves_transition_objective() -> None:
    """Check that the compressed tangent head trains and has matched BC initialization."""
    torch.manual_seed(8)
    net = Model("micro", "fork")
    torch.manual_seed(8)
    bc = Model("micro", "fork_bc")
    rgb = torch.randint(256, (8, 3, 3, 64, 96), dtype=torch.uint8)
    obs = torch.randn(8, 3, 14)
    text = torch.randn(8, 768)
    actions = torch.rand(8, 3, 4)
    val, stop, aux = net(rgb, obs, text, actions)
    torch.testing.assert_close((val, stop), bc(rgb, obs, text)[:2])
    error = net.fork_loss(rgb, obs, actions[:, :2]) + sum(aux.values()) + val.mean() + stop.mean()
    error.backward()
    for weight in [
        net.tangent.text_linear.weight,
        net.dynamics.delta.net[-1].weight,
        net.camera.trunk[0].weight,
    ]:
        assert torch.isfinite(weight.grad).all() and weight.grad.abs().sum() > 0
    net.deploy()
    assert sum(p.numel() for p in net.parameters()) < 320000
    torch.testing.assert_close((val, stop), net(rgb, obs, text)[:2])
