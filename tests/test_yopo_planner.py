"""Parity with the frozen YOPO-Simple planner, including gradients through the ESDF."""

import sys
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
import yaml
from scipy.spatial.transform import Rotation

from crazyflow.yopo import planner, world

UPSTREAM = Path(__file__).resolve().parents[1] / "sim2sim/yopo/upstream/YOPO"


@pytest.fixture
def native(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Bind the original modules. The test passes in-memory grids in place of PLY files."""
    monkeypatch.syspath_prepend(str(UPSTREAM))
    monkeypatch.setitem(
        sys.modules,
        "ruamel.yaml",
        SimpleNamespace(YAML=lambda: SimpleNamespace(load=yaml.safe_load)),
    )
    monkeypatch.setitem(sys.modules, "open3d", SimpleNamespace())
    from loss.loss_function import YOPOLoss
    from loss.safety_loss import SafetyLoss
    from policy import poly_solver, state_transform

    return SimpleNamespace(
        transform=state_transform.StateTransform(),
        poly=poly_solver,
        cost=YOPOLoss,
        safety=SafetyLoss,
    )


def test_grid_order_frames_and_selection(native: SimpleNamespace) -> None:
    rng = np.random.default_rng(227)
    obs = rng.uniform(-6, 6, (4, 9)).astype("f")
    obs[0, 6:] = [50, 0, 0]
    obs[1, 6:] = 0
    ref = native.transform
    expected = ref.prepare_input(ref.normalize_obs(torch.tensor(obs))).movedim(1, -1)
    np.testing.assert_allclose(jax.jit(planner.prepare_input)(obs), expected, atol=3e-7)

    output = rng.uniform(-1, 1, (4, 3, 5, 10)).astype("f")
    pos = rng.normal(size=(4, 3)).astype("f")
    rot = Rotation.random(4, random_state=rng).as_matrix().astype("f")
    raw = torch.tensor(output[..., :9]).movedim(-1, 1)
    body = ref.pred_to_endstate(raw).movedim(1, -1).reshape(4, 15, 3, 3).numpy()
    expected = body @ rot[:, None].swapaxes(-1, -2)
    expected[:, :, 0] += pos[:, None]
    decoded, scores = jax.jit(planner.decode)(output, pos, rot)
    np.testing.assert_allclose(decoded, expected, atol=2e-6)
    selected = output[..., 9].reshape(4, 15).argmin(1)
    np.testing.assert_array_equal(np.argmin(scores, axis=1), selected)
    np.testing.assert_allclose(
        jax.jit(planner.best)(output, pos, rot), expected[np.arange(4), selected], atol=2e-6
    )


def test_reference_quintic_and_yaw(native: SimpleNamespace) -> None:
    rng = np.random.default_rng(789)
    start, end = rng.normal(size=(2, 3, 3)).astype("f")
    start[0] += 50
    end[0] += 55
    poly = native.poly.Poly5Solver(*start, *end, 10 / 6)
    evaluate = jax.jit(planner.interpolate)
    for t in (0.0, 0.02, 0.5, 1.0, 10 / 6):
        expected = np.stack([poly.get_position(t), poly.get_velocity(t), poly.get_acceleration(t)])
        np.testing.assert_allclose(evaluate(start, end, t), expected, atol=8e-5)
    vel, target = rng.normal(size=(2, 8, 3)).astype("f")
    target[0] = 0
    prev = rng.uniform(-np.pi, np.pi, 8).astype("f")
    expected = [native.poly.calculate_yaw(v, g, y, 0.02) for v, g, y in zip(vel, target, prev)]
    yaw, yawdot = jax.jit(planner.calculate_yaw)(vel, target, prev, 0.02)
    np.testing.assert_allclose(np.stack([yaw, yawdot], axis=1), expected, atol=1e-5)


def test_loss_and_gradient(native: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """Compare both loss heads and ∂loss/∂output through the native crop and grid_sample."""
    rng = np.random.default_rng(3)
    shape = (130, 120, 80)
    x, y, z = np.ogrid[:130, :120, :80]
    field = 0.7 * np.sin(x / 5) * np.cos(y / 6) + 0.3 * np.cos(z / 4)
    fields = np.stack((0.9 + field, 0.8 - field)).astype("f")
    ids = np.array([0, 1, 0], dtype=np.int32)

    def in_memory_maps(self: torch.nn.Module, _path: str) -> list[torch.Tensor]:
        self.min_bounds = torch.tensor([world.SDF_ORIGIN] * 2)
        self.sdf_shapes = torch.tensor([shape] * 2, dtype=torch.float32)
        return [torch.tensor(f.transpose(2, 1, 0))[None, None] for f in fields]

    monkeypatch.setattr(native.safety, "get_sdf_from_ply", in_memory_maps)
    objective = native.cost()
    pos = np.asarray(world.SDF_ORIGIN, "f") + np.array(
        [[12, 12, 2], [12, 12, 10], [13, 14, 6]], "f"
    )
    rot = Rotation.random(3, random_state=rng).as_matrix().astype("f")
    obs = rng.uniform(-4, 4, (3, 9)).astype("f")
    output = rng.uniform(-0.85, 0.85, (3, 3, 5, 10)).astype("f")
    output[..., 9] = rng.uniform(0, 12, (3, 3, 5))
    raw = torch.tensor(output, requires_grad=True)
    body = native.transform.pred_to_endstate(raw[..., :9].movedim(-1, 1))
    body = body.movedim(1, -1).reshape(3, 15, 3, 3)
    world_to_body = torch.tensor(rot).transpose(1, 2)
    va_goal = torch.tensor(obs).reshape(3, 3, 3) @ world_to_body
    start = torch.stack([torch.tensor(pos), va_goal[:, 0], va_goal[:, 1]], dim=1)
    goal = torch.tensor(pos) + va_goal[:, 2]
    end = body @ world_to_body[:, None]
    end[:, :, 0] += torch.tensor(pos)[:, None]
    terms = objective(
        start.repeat_interleave(15, dim=0),
        end.reshape(-1, 3, 3),
        goal.repeat_interleave(15, dim=0),
        torch.tensor(ids),
    )
    total = sum(terms)
    regression = torch.nn.functional.smooth_l1_loss(raw[..., 9].flatten(), total.detach())
    (total.mean() + regression).backward()
    expected = torch.stack([*(c.mean() for c in terms), total.mean(), regression]).detach().numpy()

    def step(pred: jax.Array, maps: jax.Array) -> tuple[jax.Array, dict[str, jax.Array]]:
        return planner.loss(pred, pos, rot, obs, lambda points: world.query_esdf(maps, ids, points))

    (_, metrics), grad = jax.jit(jax.value_and_grad(step, has_aux=True))(output, fields)
    actual = np.array(
        [metrics[k] for k in ("smooth", "safety", "goal", "accel", "trajectory", "score")]
    )
    print("YOPO cost errors", np.abs(actual - expected))
    print("YOPO output gradient max error", np.abs(grad - raw.grad.numpy()).max())
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(grad, raw.grad.numpy(), rtol=3e-4, atol=1e-4)


def test_sampler_rotation_and_limits() -> None:
    key = jax.random.key(44)
    n = 4096
    sampler = jax.jit(planner.sample_obs)
    identity = jnp.broadcast_to(jnp.eye(3), (n, 3, 3))
    obs = np.asarray(sampler(key, identity)).reshape(n, 3, 3)
    assert np.all(obs[:, 0, 0] >= 0)
    assert np.all(np.linalg.norm(obs[:, :2], axis=-1) < 7.2)
    goal_distance = np.linalg.norm(obs[:, 2], axis=1)
    assert np.max(goal_distance) <= 10.00001
    assert 0.075 < np.mean(goal_distance < 9.999) < 0.125
    tilt = Rotation.from_euler("ZYX", [0, 20, -30], degrees=True).as_matrix().astype("f")
    yaw = Rotation.from_euler("Z", 137, degrees=True).as_matrix().astype("f")
    rotated = sampler(key, jnp.broadcast_to(yaw @ tilt, (n, 3, 3)))
    np.testing.assert_allclose(rotated.reshape(n, 3, 3), obs @ tilt, atol=4e-6)


def test_zero_error_gradient_and_safety_scale() -> None:
    def objective(output: jax.Array) -> tuple[jax.Array, dict[str, jax.Array]]:
        return planner.loss(
            output,
            jnp.zeros((1, 3)),
            jnp.eye(3)[None],
            jnp.zeros((1, 9)),
            lambda points: jnp.zeros(points.shape[:2]),
        )

    # Coincident endpoint, start and goal exercise the norm's zero subgradient.
    output = jnp.zeros((1, 3, 5, 10)).at[..., 2].set(-1.0)
    (_, metrics), grad = jax.value_and_grad(objective, has_aux=True)(output)
    np.testing.assert_allclose(metrics["safety"], np.exp(1.2 / 0.6), rtol=1e-6)
    np.testing.assert_allclose(grad[..., :9], 0)
    np.testing.assert_allclose(grad[..., 9], -1 / 15, atol=1e-7)


def test_score_selection_is_audited_without_changing_loss() -> None:
    # The second frame chooses the more expensive of two stationary candidates.
    pred = jnp.zeros((2, 3, 5, 10)).at[..., 2].set(-1.0).at[..., 9].set(3.0)
    pred = pred.at[0, 0, 0, 9].set(1.0).at[1, 0, 1, 9].set(1.0)
    distances = jnp.zeros((2, 15 * 30)).at[:, :30].set(planner.D0)
    args = (pred, jnp.zeros((2, 3)), jnp.tile(jnp.eye(3), (2, 1, 1)), jnp.zeros((2, 9)))
    base, _ = planner.loss(*args, lambda _: distances)
    result, info = planner.loss(*args, lambda _: distances, selection_metrics=True)
    np.testing.assert_array_equal(result, base)
    expected = (1.0 + np.exp(2.0)) / 2
    np.testing.assert_allclose(info["selected_cost"], expected, rtol=1e-6)
    np.testing.assert_allclose(info["selected_safety"], expected, rtol=1e-6)
    np.testing.assert_allclose(info["cost_above_minimum"], expected - 1, rtol=1e-6)
    np.testing.assert_allclose(info["minimum_cost_match"], 0.5)
