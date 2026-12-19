"""Guard deployment, action reflection, and action-conditioned next-state scoring."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from scale_nav.tof_foundation import motions
from scale_nav.tof_guard import FORMAT, GuardNet, reflect, undo
from scale_nav.tof_transition import ToFTransitionNet, TransitionPlanner


def inputs(n):
    gen = torch.Generator().manual_seed(401)
    ranges = 0.28 + torch.rand(n, 4, 8, 8, generator=gen)
    waypoints = torch.randn(n, 2, generator=gen)
    base = torch.tensor([0.14, 0.03, -0.05]).repeat(n, 1)
    prev = torch.tensor([0.07, -0.06, -0.18]).repeat(n, 1)
    return ranges, waypoints, base, prev


def test_reflection_reverses_columns_and_body_handedness():
    batch = inputs(8)
    mirrored = reflect(*batch)
    for old, new in zip(batch, reflect(*mirrored), strict=True):
        torch.testing.assert_close(old, new)
    options = motions(batch[2])
    reflected = motions(mirrored[2])
    torch.testing.assert_close(undo(reflected), options * torch.tensor([1.0, -1.0, -1.0]))
    torch.testing.assert_close(mirrored[0][:, 3], batch[0][:, 1].flip(-1))


def test_recovery_and_guard_agree_without_new_operations():
    prev = ToFTransitionNet()
    prev.recovery = (4.0, 1.0, 1.0)
    prev.risk = 8.0
    net = GuardNet()
    net.load_state_dict(prev.state_dict())
    args = inputs(24)
    torch.testing.assert_close(net.command(*args), prev.command(*args))


@torch.inference_mode()
def test_horizon_uses_forward_predictor_and_disallows_bc(tmp_path):
    net = GuardNet()
    state = {
        "format": FORMAT,
        "config": {"supervised": False},
        "model": net.state_dict(),
        "settings": [0.0, 96.0, 2.0, 1.5, 0.0, 2.0, 1.0],
        "horizon": [16.0, 4.0],
    }
    path = tmp_path / "guard.pt"
    torch.save(state, path)
    planner = TransitionPlanner(path)
    net = planner.net
    batch = inputs(5)
    ranges, waypoint, base, prev = batch
    options = motions(base)
    z = net.encode(ranges)
    costs = net.forecast_cost(z, waypoint, prev, options)
    assert costs.shape == (5, 11)
    assert torch.isfinite(costs).all()
    cmd = net.command(*batch)
    np.testing.assert_allclose(planner(*(x[0].numpy() for x in batch)), cmd[0].numpy())
    for p in net.forward_head.parameters():
        p.zero_()
    assert not torch.allclose(costs, net.forecast_cost(z, waypoint, prev, options))
    torch.testing.assert_close(net.command(ranges * 10, waypoint, base, prev), base)
    for bad in [
        {"config": {"supervised": True}},
        {"settings": [0.0, float("nan"), 0.0, 0.0, 0.0, 0.0, 0.0]},
        {"horizon": [-1.0, 0.0]},
    ]:
        with pytest.raises(ValueError):
            net.load_checkpoint(state | bad)


def test_multiple_calibration_groups_equal_individual_runs():
    torch.manual_seed(415)
    net = GuardNet()
    configs = torch.tensor(
        [[0.5, 16.0, 4.0, 1.0, 0.2, 0.0, 0.5], [0.0, 64.0, 5.0, 1.5, 0.0, 2.0, 0.0]]
    )
    args = inputs(16)
    results = []
    for row in configs:
        net.settings = row[None]
        results.append(net.command(*args))
    net.settings = configs
    batch = net.command(*(torch.cat([x, x]) for x in args))
    torch.testing.assert_close(batch, torch.cat(results))


def test_stateless_detour_triggers_only_during_lateral_nonprogress():
    from scale_nav.tof_bypass import adjust

    point = torch.tensor([[2.0, 0.0]]).repeat(3, 1)
    base = torch.tensor([[0.14, 0.0, 0.0]]).repeat(3, 1)
    previous = torch.tensor([[0.0, 0.0, 0.0], [0.1, 0.064, 0.0], [0.01, 0.064, 0.0]])
    risk = torch.full((3, 1), 32.0)
    config = torch.tensor([[0.9, 0.2, 5.0, 1.0]])
    target, steer, weight, stay = adjust(
        config, point, base, previous, risk, torch.zeros_like(risk)
    )
    torch.testing.assert_close(target[:2], point[:2])
    torch.testing.assert_close(steer[:2], base[:2])
    assert target[2, 1] > 0 and steer[2, 2] > 0 and weight[2, 0] < 32 and stay[2, 0] > 0


def test_risk_weighted_and_progress_selections_are_distinct():
    from scripts.summarize_tof_guard import POLICIES, choose, progress

    dev = {
        "rows": {
            "a": {
                **dict.fromkeys(POLICIES, "CCC"),
                "horizon-base": "RRC",
                "horizon-fit": "RTT",
                "guard-bc": "RRR",
            }
        }
    }
    assert choose(dev) == {"jepa": "horizon-base", "bc": "guard-bc"}
    dev["rows"]["a"]["horizon-base"] = "RRCC"
    dev["rows"]["a"]["horizon-fit"] = "RTTT"
    assert progress(dev) == "horizon-base"
    assert choose(dev)["jepa"] == "horizon-fit"


def test_short_detour_roundtrip_without_hidden_state(tmp_path):
    net = GuardNet()
    state = {
        "format": FORMAT,
        "config": {"supervised": False},
        "model": net.state_dict(),
        "settings": [0.0, 96.0, 2.0, 1.5, 0.0, 2.0, 1.0],
        "horizon": [0.0, 12.0],
        "bypass": [0.9, 0.2, 0.0, 1.0],
    }
    path = tmp_path / "short.pt"
    torch.save(state, path)
    worker = TransitionPlanner(path)
    net.load_checkpoint(state)
    args = inputs(6)
    with torch.inference_mode():
        expected = net.command(*args).numpy()
    order = [4, 0, 1, 4, 2, 5, 3, 0]
    for i in order:
        action = worker(*(x[i].numpy() for x in args))
        np.testing.assert_allclose(action, expected[i], atol=1e-6)
    for invalid in ([0.9, -0.2, 0.0, 1.0], [float("nan"), 0.2, 0.0, 1.0], [1.0, 0.0, 0.2]):
        with pytest.raises(ValueError):
            net.load_checkpoint(state | {"bypass": invalid})


def test_budget_guard_accepts_selected_steps_and_rejects_mismatched_controls():
    from scripts.summarize_tof_matched import check_pair

    common = {
        "adaptation": {"actual": {"episodes": 8640}, "steps": 2400},
        "bypass": [0.0, 0.2, 0.0, 1.0],
        "settings": [0.5, 32.0, 5.0, 1.5, 0.0, 0.0, 0.0],
    }
    jepa = {
        **common,
        "config": {"steps": 6000, "supervised": False},
        "step": 4500,
        "settings": [0.5, 32.0, 5.0, 1.5, 0.25, 0.0, 0.0],
        "horizon": [0.0, 4.0],
    }
    bc = {**common, "config": {"steps": 6000, "supervised": True}, "step": 6000}
    check_pair(jepa, bc)
    for override in (
        {"horizon": [0.0, 4.0]},
        {"config": {"steps": 4000, "supervised": True}},
        {"adaptation": {"steps": 2400}},
        {"bypass": [0.0, 0.5, 0.0, 1.0]},
    ):
        with pytest.raises(ValueError):
            check_pair(jepa, bc | override)
