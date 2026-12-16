"""Check coordinate frames, latent training, and deployment with interleaved sessions."""

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("module")
pytest.importorskip("cka_losses")

from scale_nav.waypoint import directional_hint, make_waypoint, targets
from scale_nav.waypoint_client import WaypointClient
from scripts.serve_waypoint import Navigator, serve, shuffle_text, track, update_waypoint


def test_straight_displacement_ignores_demo_detours():
    ep = SimpleNamespace(
        body_positions=np.array([[0, 0, 0], [-1, 0, 2], [2, 0, -3]]),
        quats=np.tile([1.0, 0.0, 0.0, 0.0], (3, 1)),
    )
    np.testing.assert_allclose(targets(ep), [[3, 2], [5, 3], [0, 0]])
    ep.body_positions[1] = [200, 0, 0]
    np.testing.assert_allclose(targets(ep)[0], [3, 2])
    assert directional_hint("Chair on your front-right") == [1, 1]
    assert directional_hint("door front-left") == [-1, 1]
    assert directional_hint("a red table") == [0, 0]


def test_advance_in_changed_coordinate_system():
    # With a 90 degree clockwise turn the original right direction becomes forward.
    before = np.array([1.0, 3.0])
    current = update_waypoint(before, np.array([1.0, 1.0, np.pi / 2]), np.array([2.0, 0.0]))
    np.testing.assert_allclose(current, [2, 0], atol=1.0e-7)
    assert track(np.array([1.0, 0.5]))[2] > 0
    np.testing.assert_allclose(track(np.zeros(2)), np.zeros(3))
    subs = shuffle_text(["a", "b", "c", "d"])
    assert set(subs) == set(subs.values()) and all(k != v for k, v in subs.items())


def test_training_prediction_and_gradients():
    torch.set_num_threads(2)
    net = make_waypoint(1)
    n = 8
    x = torch.randn(n, 4, 17, 768)
    txt = torch.randn(n, 768)
    hints = torch.zeros(n, 2)
    y = torch.rand(n, 5, 2)
    out = net(x, x[:, 0], x[:, -1], txt, hints, torch.zeros(n, 5, 1), torch.randn(n, 3, 3), y)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    for layer in (net.encoder, net.projector, net.intent_head, net.decoder, net.predictor):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in layer.parameters())
    net.eval()
    with torch.inference_mode():
        z = net.encode(x[:, 0])
        wp, stop, _ = net.decode(z, z, txt, hints, torch.zeros(n, 1))
    assert wp.shape == (n, 2) and stop.shape == (n,)


def test_server_interleaving_and_tof():
    class Vision:
        text = ("left", "right")

        def observe(self, rgb, observed, initial, yaw):
            if initial is None:
                initial = float(rgb[0, 0, 0])
            return initial, np.array([initial, 1.0 if observed == "right" else -1.0, 0.1])

    def local(ranges, point, base, prev):
        assert ranges.shape == (4, 8, 8) and ranges[3, 7, 7] == 0.25
        return base * 0.5

    def client(port, instruction):
        c = WaypointClient(f"http://127.0.0.1:{port}", "tof")
        c.reset(instruction)
        return c

    def act(c, pixel):
        return c.act(
            np.full((288, 512, 3), pixel, dtype=np.uint8),
            np.zeros(3),
            odometry=np.zeros(3),
            tof=np.full((4, 8, 8), 0.25),
        )

    nav = Navigator({"kind": "wp-tof-0"}, Vision(), local)
    with serve([nav], 0) as servers:
        a, b = [client(servers[0].server_port, key) for key in ("left", "right")]
        first = act(a, 3)
        np.testing.assert_allclose(first.waypoint, [3, -1])
        np.testing.assert_allclose(first.delta, first.base * 0.5)
        np.testing.assert_allclose(act(b, 4).waypoint, [4, 1])
        np.testing.assert_allclose(act(a, 1).waypoint, [3, -1])
        np.testing.assert_allclose(act(b, 8).waypoint, [4, 1])
