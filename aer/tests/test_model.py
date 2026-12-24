"""Verify upper policy boundaries, paired control initialization, and train/export parity."""

from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import Tensor
from torch.nn import functional as F

from aer.model import Model
from aer.probe import probe
from aer.task import sample as rooms


def sample() -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Draw a short sequence without loading simulation assets or frozen encoders."""
    rng = torch.Generator().manual_seed(231)
    rgb = torch.randint(256, (4, 3, 3, 64, 96), generator=rng, dtype=torch.uint8)
    telemetry = torch.randn(4, 3, 14, generator=rng)
    text = F.normalize(torch.randn(4, 768, generator=rng), dim=-1)
    action = torch.rand(4, 3, 4, generator=rng) * 2.0 - 1.0
    return rgb, telemetry, text, action


@pytest.mark.parametrize(
    ("variant", "train_count", "deploy_count"),
    [("small", 3727190, 3378114), ("base", 19079678, 16575466)],
)
def test_direct_path_and_export(variant: str, train_count: int, deploy_count: int) -> None:
    """A single frame produces the same command as frame zero of a longer window."""
    rgb, sensors, text, actions = sample()
    torch.manual_seed(97)
    model = Model(variant, "jepa")
    model.set_text_mean(text)
    assert sum(p.numel() for p in model.parameters()) == train_count
    torch.testing.assert_close(model.tangent.e_mean, text.mean(0))
    ctrl, stop, aux = model(rgb, sensors, text, actions)
    assert ctrl.shape == (4, 3, 4) and stop.shape == (4, 3)
    assert set(aux) == {"forward", "inverse", "tangent", "sigreg"}
    assert all(v.ndim == 0 and torch.isfinite(v) and v.requires_grad for v in aux.values())
    model.deploy()
    assert model.dynamics is None and not model.training
    with pytest.raises(ValueError):
        model.transition_probe(rgb, sensors, actions)
    assert not any(p.requires_grad for p in model.parameters())
    assert sum(p.numel() for p in model.parameters()) == deploy_count
    pred, logits, losses = model(rgb[:, :1], sensors[:, :1], text)
    torch.testing.assert_close(pred, ctrl[:, :1])
    torch.testing.assert_close(logits, stop[:, :1])
    assert losses == {}
    replica = Model(variant, "bc").deploy()
    replica.load_state_dict(model.state_dict())
    torch.testing.assert_close(replica(rgb, sensors, text)[0], ctrl)


def test_matched_bc_no_action_or_future_leak() -> None:
    """BC and JEPA share outputs at initialization and react to each allowed input."""
    rgb, sensors, text, actions = sample()
    torch.manual_seed(3)
    jepa = Model("small", "jepa")
    torch.manual_seed(3)
    bc = Model("small", "bc")
    jepa.set_text_mean(text)
    bc.set_text_mean(text)
    pred, score, _ = jepa(rgb, sensors, text, actions)
    other, logits, aux = bc(rgb, sensors, text, -actions)
    torch.testing.assert_close(pred, other)
    torch.testing.assert_close(score, logits)
    assert aux == {}
    changed = rgb.clone()
    changed[:, 1:] = 0
    ctrl, stop, _ = jepa(changed, sensors, text, -actions)
    torch.testing.assert_close(ctrl[:, 0], pred[:, 0])
    torch.testing.assert_close(stop[:, 0], score[:, 0])
    assert not torch.allclose(ctrl[:, 1:], pred[:, 1:])
    assert not torch.allclose(pred, jepa(rgb, sensors, text.roll(1, 0))[0])
    assert not torch.allclose(pred, jepa(rgb, -sensors, text)[0])


def test_transitions_use_only_actions_with_following_observations() -> None:
    """A learned action modulates future latent states after the zero-gate warmup."""
    torch.manual_seed(442)
    model = Model()
    rgb, sensors, text, actions = sample()
    model.set_text_mean(text)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    # Upstream ARPredictor initializes the condition gate to zero.
    loss = model(rgb, sensors, text, actions)[2]["forward"]
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    actions.requires_grad_(True)
    ctrl, stop, aux = model(rgb, sensors, text, actions)
    probe = model.transition_probe(rgb, sensors, actions)
    assert all(x.shape == (4, 2) and not x.requires_grad for x in probe.values())
    torch.testing.assert_close(probe["matched"].mean(), 2.0 * aux["forward"])
    assert not torch.equal(probe["matched"], probe["shuffled"])
    fixed = model.transition_probe(rgb, sensors, actions[:1].expand_as(actions))
    torch.testing.assert_close(fixed["matched"], fixed["shuffled"])
    aux["forward"].backward(retain_graph=True)
    assert actions.grad[:, :-1].abs().sum() > 0
    assert torch.count_nonzero(actions.grad[:, -1]) == 0
    (ctrl.square().mean() + stop.square().mean() + sum(aux.values())).backward()
    for module in (
        model.camera,
        model.actor,
        model.tangent,
        model.dynamics.action,
        model.dynamics.predictor,
    ):
        grads = [p.grad for p in module.parameters() if p.grad is not None]
        assert all(torch.isfinite(g).all() for g in grads)
        assert sum(g.abs().sum() for g in grads) > 0


def test_stationary_observations_and_validation() -> None:
    """Stationary windows keep the alignment loss finite."""
    rgb, sensors, text, actions = sample()
    model = Model()
    model.set_text_mean(text)
    zero = model(rgb[:, :1].expand_as(rgb), sensors[:, :1].expand_as(sensors), text, actions)
    assert all(torch.isfinite(loss) for loss in zero[-1].values())
    with pytest.raises(ValueError):
        model.set_text_mean(text[:0])
    with pytest.raises(ValueError):
        model(rgb[:, :1], sensors[:, :1], text, actions[:, :1])
    with pytest.raises(ValueError):
        Model("unknown", "jepa")


def test_delta_uses_a_train_only_residual_projection() -> None:
    """A zero output at initialization is the identity, then the network learns actions."""
    torch.manual_seed(282)
    model = Model("small", "delta")
    rgb, sensors, text, actions = sample()
    model.set_text_mean(text)
    errors = model.transition_probe(rgb, sensors, actions)
    torch.testing.assert_close(errors["matched"], errors["copied"])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss = model(rgb, sensors, text, actions)[2]["forward"]
    loss.backward()
    assert model.dynamics.delta.net[-1].weight.grad.abs().sum() > 0
    opt.step()
    opt.zero_grad(set_to_none=True)
    changed = model.transition_probe(rgb, sensors, actions)
    assert not torch.equal(changed["matched"], changed["shuffled"])
    applied = actions.detach().requires_grad_(True)
    controls, stop, aux = model(rgb, sensors, text, applied)
    aux["forward"].backward()
    assert torch.isfinite(applied.grad).all()
    assert applied.grad[:, :-1].abs().sum() > 0
    assert torch.count_nonzero(applied.grad[:, -1]) == 0
    exported = Model("small", "bc").deploy()
    exported.load_state_dict(model.deploy().state_dict())
    ctrl, score, _ = exported(rgb, sensors, text)
    torch.testing.assert_close(ctrl, controls)
    torch.testing.assert_close(score, stop)


def test_probe_validation_masks_and_singleton_tail(tmp_path: Path) -> None:
    """Cover all trajectories exactly once, including an incomplete final batch."""
    torch.manual_seed(297)
    scene, state, _, _ = rooms(6, "validation")
    flights = np.zeros((5, 4, 21), dtype=np.float32)
    flights[:, :, :12] = state[:5, None]
    flights[:2, :, 3] = 0.8
    np.savez(tmp_path / "validation.npz", scene=scene[:5], trajectory=flights)
    path = tmp_path / "best.pt"
    model = Model("small", "delta")
    torch.save(
        {
            "config": {"variant": "small", "mode": "delta", "seed": 0},
            "step": 0,
            "model": model.state_dict(),
        },
        path,
    )
    args = Namespace(
        data=tmp_path, limit=0, frames=3, batch=2, seed=231, device="cpu", checkpoints=[path]
    )
    info = probe(args)
    result = info["results"][0]
    assert info["trajectories"] == 5
    assert result["all_sensors"] == result["no_previous_action"]
    assert result["rgb_only"]["all"]["transitions"] == 10
    assert result["all_sensors"]["moving"]["transitions"] == 4
    assert result["all_sensors"]["slow"]["transitions"] == 6
    assert result["all_sensors"]["all"]["matched"] == result["all_sensors"]["all"]["copied"]


def test_fork_dynamics_and_matched_bc() -> None:
    """Keep action history out of the two targets and match both deployed controllers."""
    rgb, sensors, text, actions = sample()
    torch.manual_seed(810)
    net = Model("tiny", "fork")
    torch.manual_seed(810)
    bc = Model("tiny", "fork_bc")
    net.set_text_mean(text)
    bc.set_text_mean(text)
    altered = sensors.clone()
    altered[..., 10:] += 3
    torch.testing.assert_close(net._encode(rgb, sensors)[0], net._encode(rgb, altered)[0])
    torch.testing.assert_close(net(rgb, sensors, text)[:2], bc(rgb, sensors, text)[:2])
    # Counterfactual text is an evaluation-only option. Repeating the main text has no effect.
    torch.testing.assert_close(net(rgb, sensors, text), net(rgb, sensors, text, query_text=text))
    pair = actions[:, :2]
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    net.fork_loss(rgb, sensors, pair).backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    state = sensors.detach().requires_grad_()
    controls = pair.detach().requires_grad_()
    loss = net.fork_loss(rgb, state, controls)
    # Exchanging the two futures together with their commands is immaterial.
    torch.testing.assert_close(
        loss, net.fork_loss(rgb[:, [0, 2, 1]], sensors[:, [0, 2, 1]], pair.flip(1))
    )
    loss.backward()
    assert torch.isfinite(controls.grad).all() and (controls.grad.abs().sum(-1) > 0).all()
    assert state.grad[:, 0, :10].abs().sum() > 0
    assert torch.count_nonzero(state.grad[:, 1:]) == 0
    assert torch.count_nonzero(state.grad[:, :, 10:]) == 0
    assert net.camera.trunk[0].weight.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        bc.fork_loss(rgb, sensors, pair)
