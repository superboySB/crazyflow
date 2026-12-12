"""Check the JAX model against the frozen YOPO-Simple implementation."""

import sys
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
import yaml

from crazyflow.yopo import model

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / "assets/yopo/original/epoch50.pth"
UPSTREAM = ROOT / "sim2sim/yopo/upstream/YOPO"


def native_model(monkeypatch: pytest.MonkeyPatch) -> torch.nn.Module:
    """Use the original forward path, loading its YAML with the available parser."""
    monkeypatch.syspath_prepend(str(UPSTREAM))
    monkeypatch.setitem(
        sys.modules,
        "ruamel.yaml",
        SimpleNamespace(YAML=lambda: SimpleNamespace(load=yaml.safe_load)),
    )
    from policy.yopo_network import YopoNetwork

    return YopoNetwork()


def test_checkpoint_round_trip(tmp_path: Path) -> None:
    params, stats = model.load(ORIGINAL)
    model.save(tmp_path / "weights.npz", params, stats)
    model.save(tmp_path / "weights.pth", *model.load(tmp_path / "weights.npz"))
    source = torch.load(ORIGINAL, weights_only=True, map_location="cpu")
    destination = torch.load(tmp_path / "weights.pth", weights_only=True, map_location="cpu")
    torch.testing.assert_close(source, destination, atol=0, rtol=0)

    bad = {**stats, "image_backbone.cnn.bn1.running_var": jnp.full((64,), -1.0)}
    with pytest.raises(ValueError, match="Negative running variance"):
        model.save(tmp_path / "bad.npz", params, bad)


@pytest.mark.parametrize(
    "training, source",
    [(False, ORIGINAL), (True, ORIGINAL), (False, ROOT / "assets/yopo/jax/policy.pth")],
)
def test_agreement(monkeypatch: pytest.MonkeyPatch, training: bool, source: Path) -> None:
    policy = native_model(monkeypatch)
    policy.load_state_dict(torch.load(source, weights_only=True, map_location="cpu"), strict=True)
    policy.train(training)
    rng = np.random.default_rng(9284)
    depth = rng.random((4, 96, 160, 1), dtype=np.float32)
    depth[0] = 1
    depth[1, :, 60:98] = 0.11
    obs = rng.uniform(-1, 1, (4, 3, 5, 9)).astype(np.float32)
    with torch.no_grad():
        endpoint, score = policy(
            torch.from_numpy(depth).movedim(-1, 1), torch.from_numpy(obs).movedim(-1, 1)
        )
    expected = torch.cat((endpoint, score.unsqueeze(1)), dim=1).movedim(1, -1).numpy()
    params, stats = model.load(source if source == ORIGINAL else source.with_suffix(".npz"))
    actual, updated = jax.jit(model.apply, static_argnames="training")(
        params, stats, depth, obs, training=training
    )
    print(f"training={training} max absolute output error {np.abs(expected - actual).max():.3g}")
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=2e-4 if training else 2e-5)
    np.testing.assert_array_equal(
        np.argmin(np.asarray(actual[..., 9]).reshape(4, -1), axis=1),
        np.argmin(expected[..., 9].reshape(4, -1), axis=1),
    )
    for name, value in policy.named_buffers():
        np.testing.assert_allclose(updated[name], value.numpy(), atol=1e-5, rtol=1e-4, err_msg=name)


def test_scratch_train_and_export(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    params, stats = model.init(jax.random.key(17))
    depth = jax.random.uniform(jax.random.key(2), (2, 96, 160, 1))
    obs = jnp.ones((2, 3, 5, 9))

    def loss(p: model.Weights) -> tuple[jax.Array, model.Weights]:
        pred, updated = model.apply(p, stats, depth, obs, training=True)
        return jnp.mean(pred), updated

    (value, updated), grads = jax.jit(jax.value_and_grad(loss, has_aux=True))(params)
    assert np.isfinite(value)
    assert np.linalg.norm(grads["image_backbone.cnn.conv1.weight"]) > 0
    assert np.linalg.norm(grads["yopo_head.model.4.weight"]) > 0
    params = jax.tree.map(lambda p, g: p - 1e-4 * g, params, grads)
    model.save(tmp_path / "trained.pth", params, updated)
    policy = native_model(monkeypatch)
    policy.load_state_dict(torch.load(tmp_path / "trained.pth", weights_only=True), strict=True)
    assert int(policy.image_backbone.cnn.bn1.num_batches_tracked) == 1
