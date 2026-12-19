"""Check mirrored geometry, action conditioning and the no-image-memory interface."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("module")
pytest.importorskip("cka_losses")
pytest.importorskip("timm")

from scale_nav.metric_transition import MetricTransition
from scale_nav.transition import advance
from scripts.cache_reflected_text import reflect
from scripts.serve_waypoint import RGB_BYTES, Navigator
from scripts.train_metric import cues


def test_mirror_equivariance():
    text = "Turn left at the bright light on the front-right"
    assert reflect(text) == "Turn right at the bright light on the front-left"
    assert reflect(reflect(text)) == text
    p = torch.randn(4, 12, 2)
    u = torch.randn(4, 12, 3)
    sign = torch.tensor([1.0, -1.0, -1.0])
    torch.testing.assert_close(advance(p, u) * sign[:2], advance(p * sign[:2], u * sign))


@pytest.mark.parametrize("centered", [True, False])
def test_transition_gradient_and_inputs(centered):
    if centered:
        pytest.importorskip("centered_osj.src.models")
    torch.set_num_threads(2)
    net = MetricTransition(1, dual=True, compass=True, centered=centered)
    n = 5
    x = torch.randn(n, 4, 17, 1536)
    text = torch.randn(n, 768)
    hint = cues(torch.randn(n, 2), torch.randn(n, 4))
    prev = torch.randn(n, 4, 3)
    action = torch.randn(n, 3, 3)
    y = torch.randn(n, 4, 2)
    terms = net(
        x, x[:, -1], text, hint, prev, action, -action, y, action, x[:, :3], hint[:, :3], y[:, :3]
    )
    expected = (
        terms["supervised"]
        + 0.35 * terms["dynamics"]
        + 0.65 * terms["consistency"]
        + 0.25 * terms["progress"]
    )
    torch.testing.assert_close(terms["loss"], expected)
    expected.backward()
    for layer in (
        net.encoder,
        net.tangent_head,
        net.predictor,
        net.action_encoder,
        net.actor,
        net.radius,
    ):
        assert any(p.grad is not None and p.grad.norm() > 0 for p in layer.parameters())
    net.eval()
    with torch.inference_mode():
        z = net.encode(x.flatten(0, 1)).reshape(n, 4, -1)
        point, stop, *_ = net.decode(z, text, hint, prev)
        changed = hint[:, -1:].clone()
        if centered:
            changed[..., :2] = 99.0
        single = net.decode(z[:, -1:], text, changed, torch.zeros_like(prev[:, -1:]))
        for f, s in zip([point, stop], single[:2], strict=True):
            torch.testing.assert_close(f[:, -1:], s, rtol=1e-5, atol=1e-5)


def test_compass_is_single_scalar_and_resets():
    class Stub:
        reactive = True
        text = ("chair",)

        def observe(self, rgb, command, initial, yaw, previous):
            assert initial is None
            return None, np.array([1.0, yaw, 0.2])

    nav = Navigator({"kind": "wp-net-0", "compass": True}, Stub())
    state = {
        "session": "a" * 32,
        "step": 0,
        "instruction": "chair",
        "previous": [0.0] * 3,
        "odometry": [0.0] * 3,
    }
    nav.predict(bytes(RGB_BYTES), state)
    for i in [1, 2]:
        out = nav.predict(bytes(RGB_BYTES), {**state, "step": i, "odometry": [0.1, 0.0, 0.2]})
        np.testing.assert_allclose(out["waypoint"], [1.0, 0.2 * i])
    fresh = nav.predict(bytes(RGB_BYTES), {**state, "session": "b" * 32})
    np.testing.assert_allclose(fresh["waypoint"], [1.0, 0.0])


def test_bounded_tracker_keeps_only_displacement_and_goal():
    from scale_nav.waypoint_tracking import bounded_waypoint, rotate

    p = np.array([4.0, 0.1])
    state, out, ok = bounded_waypoint(None, np.zeros(3), 0.0, p, "sector")
    np.testing.assert_allclose(out, p)
    assert not ok
    yaw = 0.18
    for j in range(11):
        pos = state[0].copy()
        odom = np.array([0.11, -0.01, yaw if j == 0 else 0.0])
        pos += rotate(odom[:2], yaw - odom[2])
        obs = rotate(p - pos, -yaw)
        state, out, ok = bounded_waypoint(state, odom, yaw, obs, "sector")
        np.testing.assert_allclose(out, obs, atol=1e-6)
        assert ok == (np.linalg.norm(pos) >= 1.0)
    reset, point, ok = bounded_waypoint(None, np.zeros(3), 0.0, np.array([0.0, 0.0]), "start")
    np.testing.assert_allclose(point, [1.75, 0.0])
    assert not ok
    np.testing.assert_array_equal(reset[0], np.zeros(2))


def test_column_model_single_frame_and_export():
    pytest.importorskip("centered_osj.src.models")
    from scale_nav.metric_transition import load_policy

    torch.set_num_threads(1)
    model = MetricTransition(0, dual=True, compass=True, centered=True, columns=True)
    model.inference_only()
    new = load_policy(
        {
            "seed": 0,
            "dual": True,
            "compass": True,
            "centered": True,
            "columns": True,
            "inference_only": True,
            "model": model.state_dict(),
        }
    )
    frames = torch.randn(2, 17, 1536)
    with torch.inference_mode():
        torch.testing.assert_close(new.encode(frames), model.encode(frames))


@pytest.mark.parametrize("tracker", ["gate", "range", "close", "sector"])
def test_prior_controls_stop_without_history_leak(tracker):
    class Stub:
        reactive = True
        text = ("cabinet",)

        def observe(self, rgb, command, initial, yaw, previous):
            assert initial is None
            return None, np.array([0.35, 0, 0.98])

    nav = Navigator(
        {"kind": "wp-net-0", "compass": True, "carry_waypoint": True, "tracker": tracker}, Stub()
    )
    state = {
        "session": "c" * 32,
        "step": 0,
        "instruction": "cabinet",
        "previous": [0.0] * 3,
        "odometry": [0.0] * 3,
    }
    first = nav.predict(bytes(RGB_BYTES), state)
    for j in range(1, 11):
        end = nav.predict(bytes(RGB_BYTES), {**state, "step": j, "odometry": [0.12, 0.0, 0.0]})
    fresh = nav.predict(bytes(RGB_BYTES), {**state, "session": "d" * 32})
    assert first["stop"] == 0 and end["stop"] > 0.9
    assert first == fresh
    np.testing.assert_allclose(first["waypoint"], [0.35 if tracker == "gate" else 1.75, 0.0])


def test_siglip_text_fit_and_mirror():
    from scripts.serve_full import text_table

    phrases = {"left": torch.randn(768), "right": torch.randn(768)}
    fit = {"center": torch.zeros(768), "directions": torch.eye(768)}
    table = text_table(phrases, fit, "siglip", "cpu")
    for k, row in table.items():
        torch.testing.assert_close(row, torch.nn.functional.normalize(phrases[k][None]))
    with pytest.raises(ValueError):
        text_table(phrases, fit, "umt5", "cpu")


def test_track_replay_known_motion():
    from types import SimpleNamespace

    from scale_nav.waypoint import targets
    from scale_nav.waypoint_tracking import TRACKERS
    from scripts.validate_tracking import score

    x = np.linspace(0, 1, 13)
    p = np.stack([np.zeros_like(x), np.zeros_like(x), -2 * x], 1)
    ep = SimpleNamespace(body_positions=p, quats=np.tile([1.0, 0, 0, 0], (13, 1)))
    for tracker in TRACKERS:
        assert score([ep], targets(ep), tracker)["selection"] < 1e-6


def test_lead_uses_measured_velocity_and_current_frame():
    from scale_nav.waypoint_tracking import near_next_step

    point = np.array([0.85, 0.0])
    assert near_next_step(point, np.array([0.12, 0.0, 0.0]))
    assert near_next_step(point, np.array([0.0, 0.12, np.pi / 2]))
    assert not near_next_step(point, np.array([-0.12, 0.0, 0.0]))
    assert not near_next_step(np.array([1.0, 0.0]), np.array([1.0, 0.0, 0.0]))


def test_recursive_forecast_never_crosses_actions_between_episodes():
    from scripts.probe_metric_rollout import valid_starts

    ids = torch.tensor([2, 2, 2, 2, 3, 4, 4, 4, 4, 4])
    assert valid_starts(ids, 1).tolist() == [0, 1, 2, 5, 6, 7, 8]
    assert valid_starts(ids, 3).tolist() == [0, 5, 6]
    assert valid_starts(torch.tensor([1, 2, 1, 1]), 2).numel() == 0
    with pytest.raises(ValueError):
        valid_starts(ids, 0)


@pytest.mark.parametrize("mode", ["forecast", "copy"])
def test_only_one_unmodified_latent_and_measured_action_survive(monkeypatch, mode):
    from scale_nav.student_client import RGB_SHAPE
    from scripts import serve_metric as server

    class Toy(torch.nn.Module):
        def encode(self, tokens):
            return tokens

        def action_encoder(self, x):
            return x

        def forecast(self, z, action):
            return z + action[..., 0:1]

        def decode(self, z, language, hints, previous):
            return z[..., :2], z[..., 0] * 0

    class Camera(torch.nn.Module):
        def forward(self, rgb):
            return rgb[:, 0, 0, 0].float()[:, None].expand(-1, 256)

    monkeypatch.setattr(server, "load_policy", lambda ck, keep_predictor: Toy())
    ck = {
        "kind": "metric_jepa",
        "mean": torch.zeros(3),
        "std": torch.ones(3),
        "siglip_text": True,
        "text_fit": {"center": torch.zeros(768), "directions": torch.eye(768)},
    }
    table = {"door": torch.ones(768)}
    runner = server.Inference([Camera()], ck, table, table, "cpu", False, prior=mode)

    def step(x, old):
        frame = np.full(RGB_SHAPE, x, dtype=np.uint8)
        return runner.observe(frame, "door", old, 0.0, [0.12, 0.0, 0.0])

    state, a = step(2, None)
    state, b = step(4, state)
    offset = 0.06 if mode == "forecast" else 0
    np.testing.assert_allclose(a, [2, 0, 0.5])
    np.testing.assert_allclose(b, [3 + offset, 0, 0.5])
    assert state.shape == (2, 256) and torch.all(state == 4)
    _, c = step(6, state)
    np.testing.assert_allclose(c, [5 + offset, 0, 0.5])
    _, reset = step(2, None)
    np.testing.assert_array_equal(a, reset)
    if mode == "copy":
        runner = server.Inference(
            [Camera()], ck, table, table, "cpu", False, additional=(ck, ck), prior=mode
        )
        state, first = step(2, None)
        assert state.shape == (6, 256)
        _, second = step(4, state)
        np.testing.assert_array_equal(a, first)
        np.testing.assert_array_equal(b, second)


@pytest.mark.parametrize("tracker", ["forecast", "forecast-zero"])
def test_sessions_do_not_share_forecasts(tracker):
    class Stub:
        reactive = True
        text = ("chair",)

        def observe(self, rgb, command, initial, yaw, previous):
            if initial is None:
                np.testing.assert_array_equal(previous, np.zeros(3))
            else:
                np.testing.assert_allclose(previous, [0.12 if tracker == "forecast" else 0, 0, 0])
                assert initial == int(rgb[0, 0, 0])
            return int(rgb[0, 0, 0]), np.array([2.0, 0, 0])

    nav = Navigator(
        {"kind": "wp-net-0", "compass": True, "carry_waypoint": True, "tracker": tracker}, Stub()
    )
    for j in (0, 1):
        for i in (1, 2):
            nav.predict(
                bytes([i]) * RGB_BYTES,
                {
                    "session": str(i) * 32,
                    "step": j,
                    "instruction": "chair",
                    "previous": [j * 0.03, 0.0, 0.0],
                    "odometry": [j * 0.12, 0.0, 0.0],
                },
            )


def test_refit_recursive_inputs_and_frozen_weights():
    from scripts.refine_dynamics import PARTS, unlocked, unroll

    torch.set_num_threads(2)
    model = MetricTransition(1, dual=True, compass=True)
    params = unlocked(model)
    assert not model.training
    for key, param in model.named_parameters():
        assert param.requires_grad == (key.split(".")[0] in PARTS)
    states = torch.randn(4, 4, 256)
    actions = torch.randn(4, 3, 3)
    # Conditioning gates start at zero. Give them a gradient before checking action use.
    opt = torch.optim.AdamW(params, lr=0.001)
    (unroll(model, states, actions, True) - states[:, 1:]).square().mean().backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    x = unroll(model, states, actions, True)
    changed = states.clone()
    changed[:, 1:] += torch.randn_like(changed[:, 1:])
    with torch.no_grad():
        torch.testing.assert_close(x, unroll(model, changed, actions, True))
        y = unroll(model, states, actions, False)
        torch.testing.assert_close(x[:, 0], y[:, 0])
        assert not torch.allclose(y[:, 1:], unroll(model, changed, actions, False)[:, 1:])
        assert not torch.allclose(x, unroll(model, states, actions.roll(1, 0), True))
    (x - states[:, 1:]).square().mean().backward()
    assert any(p.grad is not None and p.grad.norm() > 0 for p in params)
    for name in PARTS:
        assert any(
            p.grad is not None and p.grad.norm() > 0 for p in getattr(model, name).parameters()
        )
    with pytest.raises(ValueError, match="four states"):
        unroll(model, states[:, 1:], actions, True)
