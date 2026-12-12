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

from crazyflow.yopo import model, planner

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / "assets/yopo/original/epoch50.pth"
TRAINED = ROOT / "assets/yopo/jax/policy.pth"
EPOCH50 = ROOT / "assets/yopo/epoch50/epoch50.pth"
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
    "training, source", [(False, ORIGINAL), (True, ORIGINAL), (False, TRAINED), (False, EPOCH50)]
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


@pytest.mark.parametrize("source", [ORIGINAL, TRAINED, EPOCH50])
def test_cave_inference(monkeypatch: pytest.MonkeyPatch, source: Path) -> None:
    """Check all 15 body-frame PVA candidates and the selected one on native cave frames."""
    with np.load(ROOT / "assets/yopo/evaluation/cave-io.npz", allow_pickle=False) as data:
        assert int(data["seed"]) == 6002
        np.testing.assert_array_equal(data["frame"], np.arange(426))
        depth, obs = data["depth"].astype(np.float32) / 255, data["obs"]
    n = len(obs)
    assert depth.shape == (426, 96, 160) and obs.shape == (426, 9)
    assert 0 <= depth.min() <= depth.max() <= 1
    policy = native_model(monkeypatch).eval()
    policy.load_state_dict(torch.load(source, weights_only=True, map_location="cpu"), strict=True)
    with torch.inference_mode():
        # normalize_obs writes in place, so the reference must receive its own copy.
        end, score = policy.inference(torch.from_numpy(depth[:, None]), torch.tensor(obs))
    expected = end.movedim(1, -1).reshape(n, 15, 3, 3).numpy()
    costs = score.reshape(n, 15).numpy()
    weights = model.load(source if source == ORIGINAL else source.with_suffix(".npz"))
    output, _ = jax.jit(model.apply)(*weights, depth[..., None], planner.prepare_input(obs))
    # World and body frames coincide here, as YopoNetwork.inference returns relative PVA.
    pose = jnp.zeros((n, 3)), jnp.broadcast_to(jnp.eye(3), (n, 3, 3))
    actual, scores = planner.decode(output, *pose)
    selected = costs.argmin(axis=1)
    print(
        f"{source.parent.name} max absolute PVA error {np.abs(expected - actual).max():.3g}, "
        f"score error {np.abs(costs - scores).max():.3g}, "
        f"matching selections {np.sum(scores.argmin(axis=1) == selected)}/{n}"
    )
    np.testing.assert_allclose(actual, expected, atol=3e-5, rtol=0)
    np.testing.assert_allclose(scores, costs, atol=2e-5, rtol=0)
    np.testing.assert_array_equal(scores.argmin(axis=1), selected)
    np.testing.assert_allclose(
        planner.best(output, *pose), expected[np.arange(n), selected], atol=3e-5, rtol=0
    )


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
