"""Action-conditioned loss paths, causal inference and episode isolation."""

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("module")
pytest.importorskip("cka_losses")
pytest.importorskip("timm")

from scale_nav.transition import advance, make_transition
from scripts.serve_waypoint import RGB_BYTES, Navigator
from scripts.train_transition import lookahead


@pytest.mark.parametrize("residual", [False, True])
def test_one_window_loss_and_gradients(residual):
    torch.set_num_threads(2)
    model = make_transition(2, residual=residual)
    images = torch.randn(6, 4, 17, 768)
    text = torch.randn(6, 768)
    hints = torch.tensor([[-1.0, 1.0], [1.0, 1.0], [0.0, 0.0]] * 2)
    prev = torch.randn(6, 4, 3)
    actions = torch.randn(6, 3, 3)
    out = model(
        images,
        images[:, -1],
        text,
        hints,
        prev,
        actions,
        -actions,
        torch.rand(6, 4, 2),
        motion=actions,
    )
    expected = (
        4 * out["waypoint"]
        + out["stop"]
        + out["forward"]
        + out["reg"]
        + out["local"]
        + 0.6 * out["goal"]
        + 0.4 * out["reverse"]
        + out["tangent"]
        + out["coupling"]
    )
    if residual:
        expected += 2 * out["consistency"]
    torch.testing.assert_close(out["loss"], expected)
    out["loss"].backward()
    for layer in (
        model.encoder,
        model.projector,
        model.action_encoder,
        model.actor,
        model.predictor,
        model.pred_proj,
        model.decoder,
        model.tangent_head,
    ):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in layer.parameters())
    with torch.inference_mode():
        model.eval()
        z = model.encode(images.flatten(0, 1)).reshape(6, 4, 256)
        xy, logit, m, _, _ = model.decode(z, text, hints, prev)
        assert (m.norm(dim=-1) > 0).all()
        single = model.decode(z[:, -1:], text, hints, prev[:, -1:])
        for a, b in zip([xy, logit, m], single[:3], strict=True):
            torch.testing.assert_close(a[:, -1:], b, atol=1e-5, rtol=1e-5)
        state = z[:, :-1]
        pred = model.forecast(state, model.action_encoder(actions))
        ref = model.forecast(state[:, :1], model.action_encoder(actions[:, :1]))
        torch.testing.assert_close(pred[:, :1], ref, atol=1.0e-5, rtol=1.0e-5)


def test_lookahead_clamps_to_same_episode():
    data = SimpleNamespace(starts=torch.tensor([0, 8]), lengths=torch.tensor([8, 4]))
    w = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]])
    assert lookahead(data, w, torch.tensor([0, 0, 1])).tolist() == [5, 7, 11]


def test_reactive_navigation_forgets_yaw_and_waypoints():
    class Stub:
        reactive = True
        text = ("chair",)

        def observe(self, rgb, observed, initial, yaw, previous):
            assert initial is None and yaw == 0.0
            return None, np.array([float(rgb[0, 0, 0]), previous[0], 0.3])

    nav = Navigator({"kind": "wp-net-0"}, Stub())
    state = {
        "session": "c" * 32,
        "instruction": "chair",
        "step": 0,
        "previous": [0.0] * 3,
        "odometry": [0.0] * 3,
    }
    nav.predict(bytes([2]) * RGB_BYTES, state)
    state.update(step=1, previous=[0.1, 0.0, 0.0], odometry=[0.1, 0.2, 0.3])
    out = nav.predict(bytes([1]) * RGB_BYTES, state)
    np.testing.assert_allclose(out["waypoint"], [1.0, 0.1])
    assert nav.sessions[state["session"]][2:] == (None, None, 0.0)
    with pytest.raises(ValueError):
        nav.predict(bytes([1]) * RGB_BYTES, state)
    # Optional XY is carried only by the tracker. The stub checks that the
    # network still receives no start latent or accumulated yaw.
    tracker = Navigator({"kind": "wp-net-0", "carry_waypoint": True}, Stub())
    start = {**state, "step": 0, "previous": [0.0] * 3, "odometry": [0.0] * 3}
    tracker.predict(bytes([2]) * RGB_BYTES, start)
    state["odometry"] = [0.1, 0.0, 0.0]
    tracked = tracker.predict(bytes([1]) * RGB_BYTES, state)
    np.testing.assert_allclose(tracked["waypoint"], [0.92 * 1.9 + 0.08, 0.008])
    assert tracker.sessions[state["session"]][2] is None


def test_turn_and_one_step_probe():
    from scripts.probe_transition import valid_pairs

    w = torch.tensor([[1.0, 3.0]])
    after = advance(w, torch.tensor([[1.0, 1.0, torch.pi / 2]]))
    torch.testing.assert_close(after, torch.tensor([[2.0, 0.0]]))
    data = SimpleNamespace(
        ids=torch.tensor([0, 0, 1, 1]),
        eval_idx=torch.arange(4),
        stop=torch.tensor([False, True, False, True]),
    )
    assert valid_pairs(data).tolist() == [0, 2]
    data.stop[1] = False
    with pytest.raises(ValueError):
        valid_pairs(data)
