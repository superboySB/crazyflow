"""Ensure visual-only inference, correct frame boundaries and physical reverse labels."""

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("module")
pytest.importorskip("cka_losses")

from scale_nav.geometry import advance
from scale_nav.image_goal import make_model, reverse_action
from scripts.train_image_goal import end_frames, history_batch


def test_action_inverse_in_body_frame():
    pose = np.array([2.0, 1.0, 0.4, 1.35])
    actions = torch.tensor(
        [[0.17, 0.02, 0.21], [0.02, -0.12, -0.25], [0, 0, 0]], dtype=torch.float64
    )
    rev = reverse_action(actions)
    for a, b in zip(actions, rev, strict=True):
        np.testing.assert_allclose(advance(advance(pose, a.numpy()), b.numpy()), pose, atol=1e-9)


def test_no_cross_episode_goal_or_text():
    # Four-frame windows ending before the final observation must still use the true goal.
    seq = torch.arange(15)
    data = SimpleNamespace(
        ids=torch.tensor([0] * 6 + [1] * 4 + [2] * 5),
        starts=torch.tensor([0, 6, 10]),
        lengths=torch.tensor([6, 4, 5]),
        windows=torch.tensor([[0, 1, 2, 3], [10, 11, 12, 13]]),
        images={"resnet": seq},
        prev=seq,
        actions=seq,
        stop=seq,
        inverse=seq,
        pos_weight=1.0,
    )
    assert end_frames(data, seq).tolist() == [5] * 6 + [9] * 4 + [14] * 5
    current, goal, *_ = history_batch(data, "resnet", torch.tensor([1, 0]))
    assert current[:, 0].tolist() == [10, 0] and goal.tolist() == [14, 5]


def test_loss_and_inference():
    torch.set_num_threads(2)
    net = make_model("resnet")
    assert not any("intent_head" in k or "text" in k for k in net.state_dict())
    x = torch.randn(8, 4, 17, 256)
    goal = torch.randn(8, 17, 256, requires_grad=True)
    prev = torch.randn(8, 4, 3)
    actions = torch.randn_like(prev)
    stop = torch.zeros(8, 4, dtype=torch.bool)
    stop[0, -1] = True
    y = net(x, goal, prev, actions, stop, -actions[:, :3], 3.0)
    assert torch.isfinite(y["loss"])
    torch.testing.assert_close(
        y["loss"],
        sum(v for k, v in y.items() if k not in ("loss", "reverse")) + 0.35 * y["reverse"],
    )
    y["loss"].backward()
    for m in [net.encoder, net.projector, net.actor, net.predictor, net.stop_head]:
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters())
    # Only the actor-side goal endpoint is detached. The encoder uses shared batch stats.
    z = torch.randn(3, 256, requires_grad=True)
    g = torch.randn_like(z, requires_grad=True)
    net.goal_intent(z, g).sum().backward()
    torch.testing.assert_close(z.grad, torch.full_like(z, -0.2))
    assert g.grad is None
    with pytest.raises(RuntimeError):
        net.act(x[:, 0], goal, prev[:, 0])
    net.eval()
    mu, logits = net.act(x[:, 0], goal, prev[:, 0])
    changed, _ = net.act(x[:, 0], goal.roll(1, 0), prev[:, 0])
    assert mu.shape == (8, 3) and logits.shape == (8,)
    assert not torch.equal(mu, changed)
    torch.testing.assert_close(
        net.act(x[:1, 0], goal[:1], prev[:1, 0])[0], mu[:1], atol=1e-5, rtol=1e-4
    )


def test_stop_probe_separates_final_image_from_nearby_frames():
    from scripts.check_image_stop import probe

    class ExactImage:
        def act(self, current, goal, prev):
            return None, torch.where((current == goal).all(1), 8.0, -8.0)

    frames = [torch.arange(3)[:, None], torch.arange(3, 7)[:, None]]
    result = probe(ExactImage(), frames, np.array([0, 1, 1, 0, 0, 1, 1], dtype=bool))
    assert result["endpoint"]["stops"] == result["endpoint"]["n"] == 2
    assert result["near_other"]["n"] == 2 and result["far"]["n"] == 3
    assert result["near_other"]["stops"] == result["far"]["stops"] == 0
