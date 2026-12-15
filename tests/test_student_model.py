"""Optional torch tests for the NAV0 model with the upstream JEPA and SADL modules."""

import pytest

torch = pytest.importorskip("torch")
torchvision = pytest.importorskip("torchvision")
pytest.importorskip("module")
pytest.importorskip("cka_losses")

from scale_nav.student_model import SpatialSoftmax, Student


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def window():
    torch.manual_seed(123)
    mask = torch.ones(2, 4, dtype=torch.bool)
    mask[0, -1] = False
    return {
        "rgb": torch.randint(256, (2, 4, 3, 64, 96), dtype=torch.uint8),
        "text": torch.randn(2, 768, requires_grad=True),
        "prev": torch.randn(2, 4, 3),
        "action": torch.randn(2, 4, 3),
        "mask": mask,
        "stop": (~mask).float(),
        "pos_weight": 7.0,
    }


def test_dynamic_keypoints_xy():
    layer = SpatialSoftmax()
    for height, width in [(18, 32), (4, 9)]:
        features = torch.zeros(1, 2, height, width)
        features[0, 0, 0, -1] = 100
        features[0, 1, -1, 0] = 100
        torch.testing.assert_close(layer(features), torch.tensor([[1.0, -1.0, -1.0, 1.0]]))


def test_load_torchvision_and_truncate(tmp_path):
    weights = torchvision.models.resnet18(weights=None).state_dict()
    path = tmp_path / "resnet18.pth"
    torch.save(weights, path)
    net = Student(kind="bc", backbone_path=path).eval()
    assert not hasattr(net, "predictor")
    torch.testing.assert_close(net.encoder.trunk[0].weight, weights["conv1.weight"])
    torch.testing.assert_close(net.encoder.layer3[1].conv2.weight, weights["layer3.1.conv2.weight"])
    assert not any("layer4" in name or ".fc." in name for name, _ in net.named_parameters())
    rgb = torch.zeros(1, 3, 144, 256, dtype=torch.uint8)
    mean, logits = net.act(rgb, torch.randn(1, 768), torch.zeros(1, 3))
    assert mean.shape == (1, 3) and logits.shape == (1,)


@pytest.mark.parametrize("kind", ["bc", "jepa"])
def test_training_and_gradient_boundaries(kind, window):
    net = Student(kind=kind)
    out = net(**window)
    assert out["mean"].shape == (2, 4, 3)
    assert out["stop_logits"].shape == (2, 4)
    assert out["z"].shape == (2, 4, 256)
    losses = {k: v for k, v in out.items() if k.endswith("_loss")}
    assert all(v.ndim == 0 and torch.isfinite(v) for v in losses.values())
    torch.testing.assert_close(out["loss"], sum(losses.values()))

    def gradient(loss, source):
        return torch.autograd.grad(out[loss], source, retain_graph=True, allow_unused=True)[0]

    assert gradient("stop_loss", out["z"]) is None
    assert gradient("stop_loss", net.intent_head[0].weight) is None
    assert gradient("stop_loss", net.stop_head[0].weight).abs().sum() > 0
    assert gradient("action_language_loss", net.intent_head[0].weight).abs().sum() > 0
    language_grad = gradient("action_language_loss", out["z"])
    if kind == "jepa":
        assert language_grad is None
        assert gradient("tangent_loss", out["z"]) is None
        assert gradient("tangent_loss", net.intent_head[0].weight).abs().sum() > 0
        # Only target/next-state paths can reach the final frame.
        for loss in ("action_local_loss", "forward_loss"):
            assert gradient(loss, out["z"])[:, -1].abs().sum() > 0
        assert gradient("regularization_loss", out["z"]).abs().sum() > 0
    else:
        assert set(losses) == {"action_language_loss", "stop_loss"}
        assert language_grad.abs().sum() > 0
    out["loss"].backward()
    assert window["text"].grad is None
    assert net.encoder.trunk[0].weight.grad.abs().sum() > 0
    assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())


@pytest.mark.parametrize("kind", ["bc", "jepa"])
@torch.inference_mode()
def test_terminal_mask_and_online_causality(kind, window):
    net = Student(kind)
    now = (window["rgb"][:, 0], window["text"], window["prev"][:, 0])
    with pytest.raises(RuntimeError, match="eval"):
        net.act(*now)
    net.eval()
    mean, logits = net.act(*now)
    out = net(**window)
    # Missing terminal actions, even NaNs, must never reach the prediction path.
    window["action"][0, -1] = torch.nan
    masked = net(**window)
    assert torch.isfinite(masked["loss"])
    torch.testing.assert_close(masked["action_language_loss"], out["action_language_loss"])
    window["action"][1, -1] = 100.0
    assert net(**window)["action_language_loss"] > out["action_language_loss"]

    # Alter every future observation and label. Compare with independent online inference.
    window["rgb"][:, 1:] = 0
    window["prev"][:, 1:] = 100.0
    window["action"].zero_()
    altered = net(**window)
    for result in [out, altered]:
        torch.testing.assert_close(mean, result["mean"][:, 0], rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(logits, result["stop_logits"][:, 0], rtol=1e-4, atol=1e-5)
