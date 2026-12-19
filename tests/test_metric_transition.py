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
