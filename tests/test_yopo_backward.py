"""Compare full YOPO training gradients with the frozen YOPO-Simple modules."""

import sys
from pathlib import Path
from types import SimpleNamespace

import jax
import numpy as np
import pytest
import torch
import yaml
from scipy.spatial.transform import Rotation

from crazyflow.yopo import model, planner, world

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "assets/yopo"


def _objective(
    params: model.Weights,
    stats: model.Weights,
    depth: jax.Array,
    obs: jax.Array,
    pos: jax.Array,
    rot: jax.Array,
    fields: jax.Array,
    ids: jax.Array,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    pred, _ = model.apply(params, stats, depth, planner.prepare_input(obs), training=True)
    return planner.loss(pred, pos, rot, obs, lambda xyz: world.query_esdf(fields, ids, xyz))


_backward = jax.jit(jax.value_and_grad(_objective, has_aux=True))


@pytest.mark.parametrize(
    "checkpoint", ["original/epoch50.pth", "jax/policy.pth", "epoch50/epoch50.pth"]
)
def test_training_gradients(monkeypatch: pytest.MonkeyPatch, checkpoint: str) -> None:
    """Check both loss heads and every trainable tensor, including the depth backbone."""
    monkeypatch.syspath_prepend(str(ROOT / "sim2sim/yopo/upstream/YOPO"))
    monkeypatch.setitem(
        sys.modules,
        "ruamel.yaml",
        SimpleNamespace(YAML=lambda: SimpleNamespace(load=yaml.safe_load)),
    )
    monkeypatch.setitem(sys.modules, "open3d", SimpleNamespace())
    from loss.loss_function import YOPOLoss
    from loss.safety_loss import SafetyLoss
    from policy.state_transform import state_body2world
    from policy.yopo_network import YopoNetwork

    # Use a floor and a pillar so that safety gradients depend on all three axes.
    x, y, z = np.ogrid[:120, :112, :72]
    pillar = np.hypot(x - 80, y - 57) * world.VOXEL - 0.8
    fields = np.minimum(pillar, (z - 1) * world.VOXEL).astype("f")[None]

    def in_memory_map(self: torch.nn.Module, _path: str) -> list[torch.Tensor]:
        self.min_bounds = torch.tensor([world.SDF_ORIGIN])
        self.sdf_shapes = torch.tensor([fields.shape[1:]], dtype=torch.float32)
        return [torch.from_numpy(fields[0].transpose(2, 1, 0))[None, None]]

    monkeypatch.setattr(SafetyLoss, "get_sdf_from_ply", in_memory_map)
    rng = np.random.default_rng(206)
    batch = 4
    ids = np.zeros(batch, np.int32)
    depth = rng.random((batch, 96, 160, 1), dtype=np.float32)
    pos = np.asarray(world.SDF_ORIGIN) + rng.uniform([9, 10, 2], [11, 12, 4], (batch, 3))
    pos = pos.astype("f")
    rot = Rotation.from_rotvec(rng.normal(0, 0.15, (batch, 3))).as_matrix().astype("f")
    obs = rng.uniform(-2, 2, (batch, 9)).astype("f")
    obs[:, 0] += 3
    obs[:, 6] += 8

    # Mirror YopoTrainer.forward_and_compute_loss (efb91d6). The vendored subset
    # provides the network, frame conversion and costs, but omits the dataloader.
    path = WEIGHTS / checkpoint
    policy = YopoNetwork().train()
    policy.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    p, r, state = map(torch.tensor, (pos, rot, obs))
    goal, vel, acc = state_body2world(p, r, state[:, 6:], state[:, :3], state[:, 3:6])
    start = torch.stack((p, vel, acc), dim=1)
    end, scores = policy.inference(torch.from_numpy(depth).movedim(-1, 1), state)
    body = end.movedim(1, -1).reshape(-1, 9)
    endpoint = state_body2world(
        p.repeat_interleave(15, 0), r.repeat_interleave(15, 0), *body.chunk(3, dim=1)
    )
    costs = YOPOLoss()(
        start.repeat_interleave(15, 0),
        torch.stack(endpoint, dim=1),
        goal.repeat_interleave(15, 0),
        torch.from_numpy(ids),
    )
    labels = sum(costs)
    score = torch.nn.functional.smooth_l1_loss(scores.flatten(), labels.detach())
    loss = labels.mean() + score
    loss.backward()

    (actual, metrics), grads = _backward(*model.load(path), depth, obs, pos, rot, fields, ids)
    np.testing.assert_allclose(actual, loss.detach(), atol=1e-4, rtol=1e-4)
    names = ("smooth", "safety", "goal", "accel", "score")
    expected = torch.stack([term.mean() for term in (*costs, score)]).detach()
    np.testing.assert_allclose([metrics[k] for k in names], expected, atol=1e-4, rtol=1e-4)

    # A few ReLUs can change sign under float32 reduction order differences.
    # Bound the gradient error both per tensor and over the whole network.
    assert grads.keys() == dict(policy.named_parameters()).keys()
    err2 = norm2 = 0.0
    for name, param in policy.named_parameters():
        ref = param.grad.numpy()
        grad = np.asarray(grads[name])
        if grad.ndim == 4:
            grad = grad.transpose(3, 2, 0, 1)  # HWIO -> OIHW
        assert grad.shape == ref.shape
        error = float(np.linalg.norm(grad - ref))
        magnitude = float(np.linalg.norm(ref))
        assert error <= 0.02 * magnitude + 1e-6, (name, error, magnitude)
        err2 += error**2
        norm2 += magnitude**2
    relative = np.sqrt(err2 / norm2)
    print(f"{checkpoint} full gradient relative L2 error {relative:.3g}")
    assert relative < 0.005
