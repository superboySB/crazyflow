"""Regression checks for full JEPA batches, split boundaries and gradient paths."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("module")
pytest.importorskip("cka_losses")

from scale_nav.full_dataset import FullData, epoch_batches, partitions
from scale_nav.full_student import fit_text, make_model, transform_text, visual_pretrain
from scripts.train_full import validate


def test_train_and_validation_group_exclusion():
    rows = [{"split": "train", "group": "a"}, {"split": "val", "group": "b"}]
    assert partitions(rows) == ([0], [1])
    rows[1]["group"] = "a"
    with pytest.raises(ValueError, match="Shared"):
        partitions(rows)


def test_epoch_batch_coverage():
    gen = torch.Generator().manual_seed(4)
    batches = epoch_batches(15, 8, gen, "cpu")
    assert len(batches) == 2
    flat = torch.cat(batches)
    assert sorted(flat[:15].tolist()) == list(range(15))
    assert flat[-1] == flat[0]


def test_video_sampling_covers_longest_clip_without_crossing_boundaries():
    n = torch.arange(4, 55)
    starts = n.cumsum(0) - n
    data = SimpleNamespace(
        train_ids=torch.arange(len(n)),
        lengths=n,
        starts=starts,
        device="cpu",
        images={"resnet": torch.arange(n.sum())},
        texts={"siglip": torch.arange(len(n))},
        commands=torch.arange(len(n)),
    )
    frames = torch.stack(
        [FullData.web(data, "nav0", data.train_ids, epoch)[0] for epoch in range(14)]
    )
    for i, (first, count) in enumerate(zip(starts.tolist(), n.tolist(), strict=True)):
        assert frames[:, i].unique().tolist() == list(range(first, first + count))


def test_text_fit_ignores_validation_features():
    x = torch.randn(10, 768)
    fitted = fit_text(x[:7])
    original = transform_text(x, fitted)
    x[7:] = 100.0
    torch.testing.assert_close(transform_text(x, fitted)[:7], original[:7])
    torch.testing.assert_close(original.norm(dim=-1), torch.ones(10))


def test_pretraining_does_not_update_actor_or_stop():
    net = make_model("nav0")
    output = visual_pretrain(
        net, torch.randn(8, 4, 17, 256), torch.randn(8, 768), torch.arange(8) // 2
    )
    output["loss"].backward()
    assert torch.isfinite(output["loss"])
    for module in [net.encoder, net.intent_head, net.projector]:
        assert any(p.grad is not None and p.grad.abs().max() > 0 for p in module.parameters())
    for module in [net.actor, net.stop_head, net.predictor, net.action_encoder]:
        assert all(p.grad is None for p in module.parameters())


def test_full_heldout_diagnostics_match_act():
    net = make_model("nav0", kind="bc").eval()
    data = SimpleNamespace(
        device="cpu",
        eval_idx=torch.arange(4, 12),
        stop=torch.arange(12) % 4 == 3,
        ids=torch.arange(12) // 4,
        starts=torch.arange(3) * 4,
        lengths=torch.tensor([4] * 3),
        commands=torch.tensor([0, 0, 1]),
        rows=[{}, {}, {}],
        va=[{"group": "s"}, {"group": "t"}],
        images={"resnet": torch.randn(12, 17, 256)},
        actions=torch.randn(12, 3),
        prev=torch.randn(12, 3),
        std=torch.ones(3),
        mean=torch.zeros(3),
        texts={"siglip": torch.randn(2, 768)},
        train_ids=torch.tensor([0]),
        val_ids=torch.tensor([1, 2]),
    )
    out = validate(net, data, "nav0", diagnostics=True)
    assert out["frames"] == 8 and out["actions"] == 6
    assert out["seen_command_actions"] == out["unseen_command_actions"] == 3
    assert set(out["scene_episode_mae"]) == {"s", "t"}
    idx = data.eval_idx[~data.stop[data.eval_idx]]
    mu, _ = net.act(
        data.images["resnet"][idx],
        data.texts["siglip"][data.commands[data.ids[idx]]],
        data.prev[idx],
    )
    assert out["normalized_mae"] == pytest.approx(
        (mu - data.actions[idx]).abs().mean().item(), abs=1e-6
    )
