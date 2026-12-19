"""Check local action candidates, transition learning and its deployed interface."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from scale_nav.rollout import LIMITS
from scale_nav.tof_transition import FORMAT, ToFTransitionNet, TransitionPlanner
from scripts.train_tof_foundation import Simulator, track


def require_training():
    pytest.importorskip("triton")
    pytest.importorskip("cka_losses")


def test_deploy_no_geometry_or_history(tmp_path):
    net = ToFTransitionNet()
    with torch.no_grad():
        net.actor[-1].weight.zero_()
        net.actor[-1].bias.zero_()
        net.actor[-1].bias[9] = 10
    path = tmp_path / "checkpoint.pt"
    torch.save({"format": FORMAT, "model": net.state_dict()}, path)
    planner = TransitionPlanner(path)
    free = np.full((4, 8, 8), 4.0, dtype=np.float32)
    wall = free.copy()
    wall[0] = 0.6
    args = ([2.0, 0.0], [0.14, 0.0, 0.0], [0.0, 0.0, 0.0])
    action = planner(wall, *args)
    np.testing.assert_allclose(planner(free, *args), args[1])
    assert (np.abs(action) <= LIMITS).all() and action[1] > 0.06
    np.testing.assert_allclose(planner(wall, *args), action)
    np.testing.assert_allclose(planner(wall, args[0], [0.0, 0.0, 0.23], args[-1]), [0.0, 0.0, 0.23])
    with pytest.raises(ValueError):
        planner(free * 2, *args)
    with pytest.raises(ValueError):
        planner(free[:3], *args)
    with pytest.raises(ValueError):
        planner(np.full_like(free, np.nan), *args)
    assert not any(param.requires_grad for param in planner.net.parameters())


def test_pair_frames_and_costs():
    require_training()
    from scale_nav.geometry import heading
    from scripts.tof_pairs import body_to_xz, forecast, trajectory_cost, xz_to_body

    points = torch.tensor([[1.2, 0.5], [3.0, -0.2]])
    yaw = torch.tensor([0.4, -0.5])
    world = body_to_xz(points, yaw)
    torch.testing.assert_close(xz_to_body(world, yaw), points)
    for p, y, w in zip(points, yaw, world, strict=True):
        np.testing.assert_allclose((heading(float(y)) @ p.numpy()) * [1, -1], w, atol=1e-6)
    base = track(points)
    previous = torch.zeros((2, 3))
    paths = forecast(base, previous)
    assert paths.shape == (2, 11, 5, 2)
    torch.testing.assert_close(paths[:, 0, 0], base[:, :2] * 0.29)
    d = torch.ones((2, 11, 5))
    d[:, 0, 2:] = -1
    costs = trajectory_cost(points, base, previous, paths, d, 0.1)
    assert (costs.argmin(-1) != 0).all()


@pytest.mark.parametrize("transition", [True, False])
def test_transition_losses_and_gradient_paths(transition):
    require_training()
    from scripts.train_tof_transition import losses, synthetic

    torch.manual_seed(117)
    net = ToFTransitionNet()
    sim = Simulator(256, "cpu", 119)
    batch = synthetic(sim, 0.1)
    row = losses(net, batch, transition)
    assert torch.isfinite(row["loss"])
    row["loss"].backward()
    for layer in [net.view, net.project, net.actor, net.intent, net.danger]:
        assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in layer.parameters())
    assert all((p.grad is not None) == transition for p in net.forward_head.parameters())
    if transition:
        z = net.encode(batch[0])
        assert not torch.allclose(
            net.predict(z, batch[6], batch[4]), net.predict(z, batch[6].roll(1, 0), batch[4])
        )


def test_raycast_signed_clearance(tmp_path):
    pytest.importorskip("triton")
    from scripts.tof_raycast import Rooms

    path = tmp_path / "room.npz"
    shape = (5, 6)
    np.savez(
        path,
        columns=np.zeros(shape, np.int32),
        occupied=np.zeros((1, 2), bool),
        field=np.arange(30).reshape(shape).astype(np.float32),
        origin=np.zeros(3, np.float32),
        offset=np.array([0.25, 0.4], np.float32),
        poses=np.zeros((1, 4), np.float32),
        endpoints=np.zeros((1, 2, 4), np.float32),
    )
    room = Rooms(tmp_path, ["room"], "cpu")
    coords = torch.tensor([[[0.25, 0.4], [0.30, 0.425], [99.0, 99.0]]])
    assert room.sdf(torch.tensor([0]), coords).tolist() == [[0.0, 13.0, -1.0]]


def test_risk_calibration_deployment_and_probe_agree(tmp_path):
    pytest.importorskip("triton")
    from scripts.probe_tof_rooms import policy

    net = ToFTransitionNet()
    with torch.no_grad():
        net.actor[-1].weight.zero_()
        net.actor[-1].bias.fill_(-9.0)
        net.actor[-1].bias[0] = 2.0
        net.actor[-1].bias[5] = 1.0
        net.danger[-1].weight.zero_()
        net.danger[-1].bias.fill_(7.0)
        net.danger[-1].bias[5] = -7.0
    path = tmp_path / "score.pt"
    torch.save({"format": FORMAT, "model": net.state_dict(), "risk": 8.0}, path)
    planner = TransitionPlanner(path)
    probe = policy(path, "cpu")
    assert probe.risk == planner.net.risk == 8.0
    args = [
        torch.full((1, 4, 8, 8), 0.65),
        torch.tensor([[2.0, 0.0]]),
        torch.tensor([[0.14, 0.0, 0.0]]),
        torch.zeros(1, 3),
    ]
    a = planner(*(t.numpy()[0] for t in args))
    b = probe.command(*args).detach().numpy()[0]
    np.testing.assert_allclose(a, b)
    assert a[0] < 0 and net.command(*args)[0, 0] > 0


def test_fixture_balances_occluded_and_clear_pairs():
    pytest.importorskip("shapely")
    import shapely as sh

    from scripts.tof_holdout import make_pairs

    area = sh.box(-2, -2, 2, 2).difference(sh.box(-0.3, -0.35, 0.3, 0.35))
    pairs = make_pairs(area, 0.1, 1745, 4)
    lines = sh.linestrings(pairs[:, :, :2] * [1, -1])
    np.testing.assert_array_equal(sh.covers(area, lines), [True] * 4 + [False] * 4)
    assert np.all((sh.length(lines) >= 1.6) & (sh.length(lines) <= 5.0))


def test_lateral_continuity_and_recovery_bounds():
    net = ToFTransitionNet()
    with torch.no_grad():
        net.actor[-1].weight.zero_()
        net.actor[-1].bias.fill_(-9.0)
        net.actor[-1].bias[2] = 2.0
        net.actor[-1].bias[7] = 1.0
    net.load_checkpoint({"model": net.state_dict(), "recovery": (4.0, 1.0, 1.0)})
    ranges = torch.full((2, 4, 8, 8), 0.6)
    point = torch.tensor([[2.0, 0.0]]).repeat(2, 1)
    base = torch.tensor([[0.14, 0.0, 0.0]]).repeat(2, 1)
    previous = torch.tensor([[0.01, 0.064, 0.12], [0.01, 0.0, 0.0]])
    u = net.command(ranges, point, base, previous)
    assert u[0, 1] > 0 and u[1, 1] < 0
    for kwargs in [{"risk": float("nan")}, {"recovery": (-0.1, 1.0, 0.0)}, {"risk": 15.0}]:
        with pytest.raises(ValueError):
            net.load_checkpoint({"model": net.state_dict(), **kwargs})


def test_paired_bootstrap_uses_actual_room_size():
    from scripts.summarize_tof_transition import POLICIES, stats

    rooms = {
        "a": {"blocked": "1", **dict.fromkeys(POLICIES, "C"), "jepa": "R"},
        "b": {"blocked": "000", **dict.fromkeys(POLICIES, "TTT")},
    }
    table = stats(rooms)
    assert table["policies"]["jepa"]["blocked"] == [1, 0, 0]
    assert table["paired"]["jepa minus bc"]["delta_pp"] == [25.0, -25.0, 0.0]
    assert table["paired"]["jepa minus bc"]["ci95_pp"] == [[0.0, 100.0], [-100.0, 0.0], [0.0, 0.0]]
    rooms["a"]["jepa"] = "CR"
    with pytest.raises(ValueError):
        stats(rooms)


@pytest.mark.parametrize("term,n", [("collision", 1), ("reached", 2)])
def test_flight_probe_only_complete_intervals(term, n):
    from scripts.probe_tof_flight import transitions

    class Sensor:
        def sense(self, p):
            return p.copy()

    row = {
        "poses": [[0.0, 0.0, 0.35, 0.0], [0.01, 0.0, 0.35, 0.0], [0.13, 0.0, 0.35, 0.0]],
        "issued_action3": [[0.09, 0.0, 0.0], [0.13, 0.0, 0.0]],
        "steps": 2,
        "termination": term,
        "floor_y_m": 3.0,
    }
    obs, nxt, action, prev = transitions(row, Sensor())
    assert len(action) == n
    np.testing.assert_allclose(obs[:, 2], 3.35)
    np.testing.assert_allclose(nxt[:, 0], [0.01, 0.13][:n])
    np.testing.assert_allclose(prev[0], 0)
    np.testing.assert_allclose(prev[1:], action[:-1])
    row["steps"] = 1
    with pytest.raises(ValueError):
        transitions(row, Sensor())
