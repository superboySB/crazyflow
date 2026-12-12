"""Regression tests for clearance, sensing and differentiable flight."""

import xml.etree.ElementTree as ET
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from crazyflow.paths import resource_path
from zuanfeng import physics as ph
from zuanfeng import policy, task, train
from zuanfeng.camera import camera_model
from zuanfeng.rollout import Trace, rollout
from zuanfeng.tb import log_record


def test_physical_scale_and_camera() -> None:
    root = ET.parse(resource_path("assets/drones/cf21B_500.xml"))
    box = root.find(".//geom[@name='col_box']")
    np.testing.assert_allclose(task.BOX, np.fromstring(box.get("size"), sep=" "))
    np.testing.assert_allclose(task.WIDTH / 0.14, 0.64 / 0.34)
    assert task.HEIGHT < 0.04 * 0.2 / 0.13
    np.testing.assert_allclose((task.HEIGHT - 0.04) / 2, 0.0075)
    model = camera_model(np.array([task.WIDTH, task.HEIGHT]) / 2)
    np.testing.assert_allclose(model.cam_pos[0], [0.03, 0, 0])
    f = 240 / np.tan(np.deg2rad(model.cam_fovy[0] / 2))
    np.testing.assert_allclose(f, 320 / np.tan(np.pi / 3))
    assert not model.vis.headlight.active


def test_zero_clearance_contact_and_first_hit() -> None:
    s = task.sample(jax.random.key(4), 5, roll=0.0)
    # Forward flight, one brief contact between decisions, tilt, a miss, invalid state.
    x = jnp.zeros((12, 5, 17)).at[..., 6].set(1.0)
    x = x.at[..., 0].set(jnp.linspace(-0.35, 0.35, len(x))[:, None])
    x = x.at[4, 1, 2].set(0.009)
    x = x.at[5, 1, 2].set(0.0075)
    x = x.at[:, 2, 3].set(jnp.sin(jnp.deg2rad(3.5)))
    x = x.at[:, 2, 6].set(jnp.cos(jnp.deg2rad(3.5)))
    x = x.at[:, 3, 0].set(-0.2).at[-1, 4, 0].set(jnp.nan)
    overlap, clearance = task.geometry(x, s.roll, s.half)
    assert not overlap[4, 1] and overlap[5, 1]
    np.testing.assert_allclose(clearance[5, 1], 0, atol=1e-8)
    marks = task.assess(x, s)
    np.testing.assert_array_equal(marks["success"], [True, False, False, False, False])
    assert marks["event_tick"][1] == 6 and marks["event_frame"][1] == 1
    assert not marks["valid"][4]


def test_native_latency_and_disturbances() -> None:
    s = task.sample(jax.random.key(88), 2)
    prev = jnp.broadcast_to(ph.NEUTRAL, (2, 4))

    def step(cmd: jax.Array) -> jax.Array:
        return ph.step(s.initial, prev, cmd, s.disturbances[0])[1]

    a, b = step(prev), step(prev.at[:, 0].set(0.3))
    np.testing.assert_array_equal(a[:4], b[:4])
    assert jnp.max(jnp.abs(a[4] - b[4])) > 1.0
    assert jnp.all((s.disturbances[..., 0] >= 0.8) & (s.disturbances[..., 0] <= 1.2))
    assert jnp.all(jnp.diff(s.disturbances.reshape(-1, 2, 5)[..., 1], axis=0) <= 0.0)
    assert jnp.max(jnp.abs(s.disturbances[..., 2:])) > 0.01


def test_bptt_finite_and_reference_does_not_enter_actor() -> None:
    params = policy.load_policy("assets/policy.npz")
    s = task.sample(jax.random.key(32), 4)

    @jax.jit
    def forward(p: policy.Params, scene: task.Scene) -> Trace:
        return rollout(p, scene, stable_grad=True)

    a = forward(params, s)
    b = forward(params, s._replace(ref=s.ref + 1))
    np.testing.assert_array_equal(a.ticks, b.ticks)
    assert jnp.any(a.cost != b.cost)

    # Training updates individual actors. Keep the gradient check independent
    # of the packaged inference-only routing thresholds and checkpoint changes.
    params = policy.init_rate(jax.random.key(123))

    def loss(p: policy.Params, remat: bool) -> jax.Array:
        tr = rollout(p, s, augment=True, stable_grad=True, remat=remat)
        return sum(v.mean() for v in train.costs(tr, s, 0.5))

    backward = jax.jit(jax.grad(loss), static_argnums=(1,))
    grads = backward(params, False)
    compact = backward(params, True)
    # Recomputing changes FP32 reduction order. Compare the complete update vector.
    from jax.flatten_util import ravel_pytree

    g, h = ravel_pytree(grads)[0], ravel_pytree(compact)[0]
    assert jnp.linalg.norm(g - h) < 0.005 * jnp.linalg.norm(g)
    assert jnp.vdot(g, h) > 0.99995 * jnp.linalg.norm(g) * jnp.linalg.norm(h)
    for grad in jax.tree.leaves(grads):
        assert jnp.all(jnp.isfinite(grad))
    assert jnp.linalg.norm(grads["embed_w"][:8]) > 0


def test_tensorboard(tmp_path: Path) -> None:
    for i in [0, 1]:
        log_record(
            tmp_path,
            dict(step=i, success=0.125 * i, update=[1.5], samples=128 * i),
            dict(update_names=["objective"]),
        )
    events = EventAccumulator(str(tmp_path / "tensorboard")).Reload()
    assert [e.value for e in events.Scalars("validation/success")] == [0.0, 0.125]
    assert events.Scalars("train/objective")[-1].value == 1.5
    assert events.Scalars("progress/samples")[-1].value == 128


def test_heading_jitter_changes_only_initial_orientation() -> None:
    key = jax.random.key(123)
    original = task.sample(key, 128)
    limit = np.deg2rad(5.0)
    jittered = task.sample(key, 128, heading_jitter=limit)
    np.testing.assert_array_equal(original.initial[:, :3], jittered.initial[:, :3])
    np.testing.assert_array_equal(original.initial[:, 7:], jittered.initial[:, 7:])
    for a, b in zip(original[1:-1], jittered[1:-1], strict=True):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(
        jax.random.key_data(original.sensor_keys), jax.random.key_data(jittered.sensor_keys)
    )
    np.testing.assert_array_equal(ph.angles(jittered.initial), np.zeros((128, 2)))
    yaw = 2 * np.arctan2(jittered.initial[:, 5], jittered.initial[:, 6])
    assert np.min(yaw) < -0.8 * limit and np.max(yaw) > 0.8 * limit
    assert np.max(np.abs(yaw)) <= limit
