"""Offset pairs must refer to the same target, and stay inside training episodes."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("module")
pytest.importorskip("timm")
pytest.importorskip("cka_losses")

from scale_nav.transition import advance
from scripts import train_offset as offset


def test_pair_reflects_image_command_yaw_goal_and_camera_shift():
    d = SimpleNamespace(device="cpu")
    d.ids = torch.arange(3)
    d.frame = torch.tensor([[2]])
    d.x = torch.arange(6).view(6, 1)
    d.phrases = torch.arange(4).view(2, 1, 2)
    d.views = torch.tensor([0, 1]).reshape(2, 1, 1, 1)
    d.yaw = torch.tensor([0.0, 0.0, 0.1])
    d.offset = torch.tensor([[[0.1, -0.16, 0.32]]])
    original = torch.tensor([1.5, 0.3])
    goal = advance(original, d.offset[0, 0])
    d.loc = torch.cat([goal, torch.tensor([0.42])]).view(1, 1, 3)
    zero = torch.zeros(2, dtype=torch.long)
    x, text, hints, motion, y = offset.pair(d, zero, zero, torch.arange(2), 1 - zero)
    assert x[..., 0].tolist() == [[2, 0], [5, 1]]
    assert text.tolist() == [1, 3]
    torch.testing.assert_close(hints[0], -hints[1])
    torch.testing.assert_close(hints[:, 1, 2], hints[:, 0, 2] + motion[:, 2])
    goals = original * torch.tensor([[1.0, 1.0], [1.0, -1.0]])
    torch.testing.assert_close(y, advance(goals, motion))


def test_offsets_never_draw_unfiltered_or_validation_episodes(monkeypatch):
    d = SimpleNamespace(device="cpu", train_ids=torch.tensor([2, 7, 11]))

    class Inspection(Exception):
        pass

    def inspect(data, ep, k, *args):
        assert set(ep.tolist()) == {2, 7, 11}
        assert k.min() >= 4 and k.max() < offset.COUNT
        raise Inspection

    monkeypatch.setattr(offset, "pair", inspect)
    with pytest.raises(Inspection):
        offset.view_losses(None, d, 256)


def test_parent_and_ablation_flags():
    assert offset.RECIPES["jepa"] == ("jepa", True, True)
    assert offset.RECIPES["bc"] == ("bc", True, True)
    assert offset.RECIPES["views"] == ("jepa", True, False)
    assert offset.RECIPES["repeat"] == ("jepa", False, False)
    assert offset.RECIPES["repeat-bc"] == ("bc", False, False)


def test_only_distance_changes_offset_mass():
    w = offset.offset_weights(torch.tensor([0.1, 1.49, 1.5, 1.9]))
    torch.testing.assert_close(w.mean(), torch.tensor(1.0))
    torch.testing.assert_close(w[2:], w[:2] * 8.0)
    torch.testing.assert_close(offset.offset_weights(torch.ones(5) * 3.0), torch.ones(5))


def test_holdout_probe_splits_equal_boundary_into_far_group():
    from scripts.offset_probe import measure

    labels = torch.tensor([[1.0, 0.0], [1.5, 0.0]])
    prediction = torch.tensor([[1.0, 0.0], [0.0, 1.5]])
    stats = measure(prediction, labels)
    assert stats["close_m"] == pytest.approx(0.0)
    assert stats["far_m"] == pytest.approx(1.5 * 2**0.5)
    assert stats["far_degrees"] == pytest.approx(90.0)
    assert stats["far_bias_m"] == pytest.approx(0.0)
    assert stats["off_path_m"] == pytest.approx(stats["far_m"] * 0.5)


def test_equal_distance_weighting_reduces_to_uniform_loss(monkeypatch):
    class Stub:
        scale = torch.tensor([2.0, 1.0])

        def encode(self, x):
            return x

        def decode(self, z, *args):
            return z[..., :2], z[..., 2]

    def sample(data, ep, k, *args):
        n = len(k)
        x = torch.arange(n * 2 * 3, dtype=torch.float32).reshape(n, 2, 3) / 20
        return x, None, torch.zeros(n, 2, 3), torch.zeros(n, 3), torch.full((n, 2), 2.0)

    monkeypatch.setattr(offset, "pair", sample)
    d = SimpleNamespace(device="cpu", train_ids=torch.tensor([0]))
    torch.testing.assert_close(
        offset.view_losses(Stub(), d, 5), offset.view_losses(Stub(), d, 5, far=True)
    )


def test_validation_binding_and_probe_consistency():
    from scripts.summarize_offset import REPORT, ROOT, read, verify

    data = read(REPORT)
    parent = ROOT / "assets/short"
    assert verify(data["training"], parent, data["probe"]) == data["statistics"]
    data["probe"]["models"]["bc"][0]["far_m"] += 0.2
    with pytest.raises(ValueError, match="offset probe"):
        verify(data["training"], parent, data["probe"])
    data["training"]["jepa"][1]["config"]["parent"] = "unrelated"
    with pytest.raises(ValueError, match="parent"):
        verify(data["training"], parent, data["probe"])
