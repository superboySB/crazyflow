"""Offline regression against released HDF5 and PX4 self-tests, frames and timing."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from raptor.official import (
    load_weights,
    observation,
    observation_ned,
    policy,
    reset,
    step,
    to_px4_motors,
)
from raptor.official.weights import CHECKPOINT_SHA256, TENSOR_SHA256, tensor_digest

DATA = Path(__file__).resolve().parents[1] / "release" / "official"


@pytest.fixture(scope="module")
def weights():
    return load_weights()


def test_verified_release_and_changed_weight_detection(weights, tmp_path):
    report = json.loads((DATA / "parity.json").read_text())
    assert report["checkpoint_sha256"] == CHECKPOINT_SHA256
    params = jax.tree.map(np.array, weights)
    assert sum(a.size for a in params.values()) == report["parameters"] == 2084
    assert tensor_digest(params) == report["tensor_sha256"] == TENSOR_SHA256
    assert report["hdf5"]["outside_unit_interval"] == 1491
    for group in ("hdf5", "px4"):
        for series in ("numpy_vs_stored", "jax_vs_stored", "jax_vs_numpy", "jax_hidden_vs_numpy"):
            assert report[group][series]["maximum"] < 5e-6
    assert [(r["ratio"], r["clipped_history"]) for r in report["clock"]] == [
        (1, True),
        (1, False),
        (4, True),
        (5, True),
    ]
    assert all(
        r[key]["maximum"] < 5e-6 for r in report["clock"] for key in ("raw", "hidden", "history")
    )
    old = params["input_weight"][0, 0]
    params["input_weight"][0, 0] = np.nextafter(old, np.float32(1.0))
    np.savez(tmp_path / "changed.npz", **params)
    with pytest.raises(ValueError, match="published checkpoint"):
        load_weights(tmp_path / "changed.npz")


def test_both_official_sequences_jit_vmap_and_recurrent_memory(weights):
    with np.load(DATA / "vectors.npz", allow_pickle=False) as f:
        x = jnp.asarray(np.concatenate([f["h5_input"], f["px4_input"]], axis=1))
        y = np.concatenate([f["h5_output"], f["px4_output"]], axis=1)
    assert x.shape == (500, 4, 22) and y.shape == (500, 4, 4)

    def one(p, obs):
        return jax.lax.scan(lambda h, o: policy(p, h, o), reset(p).hidden, obs)[1]

    raw = jax.jit(jax.vmap(one, in_axes=(None, 1), out_axes=1))(weights, x)
    np.testing.assert_allclose(raw, y, rtol=0, atol=5e-6)
    assert np.count_nonzero(np.abs(np.asarray(raw)[:, :2]) > 1) == 1491
    _, independent = policy(weights, reset(weights).hidden, x)
    assert float(jnp.mean(jnp.abs(independent - y))) > 0.30


def test_ned_frd_and_enu_flu_describe_the_same_motion():
    rng = np.random.default_rng(7061)
    pos, vel, omega, goal, speed = rng.normal(size=(5, 83, 3)).astype(np.float32)
    r = Rotation.from_rotvec(omega).as_matrix().astype(np.float32)
    yaw = rng.uniform(-np.pi, np.pi, 83).astype(np.float32)
    prev = rng.uniform(-1, 1, size=(83, 4)).astype(np.float32)
    # Body axes change right/down into left/up. World axes swap N and E and flip D.
    ned = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], np.float32)
    frd = np.diag(np.array([1, -1, -1], np.float32))
    expected = observation(pos, r, vel, omega, goal, speed, yaw, prev)
    converted = jax.jit(observation_ned)(
        pos @ ned,
        ned @ r @ frd,
        vel @ ned,
        omega @ frd,
        goal @ ned,
        speed @ ned,
        np.pi / 2 - yaw,
        prev,
    )
    np.testing.assert_allclose(converted, expected, rtol=0, atol=1.5e-6)
    unclipped = observation(pos, r, vel, omega, goal, speed, yaw, prev, False)
    inv = Rotation.from_euler("z", -yaw[:, None]).as_matrix()
    np.testing.assert_allclose(
        unclipped[:, :3], np.einsum("bij,bj->bi", inv, pos - goal), atol=5e-7
    )
    np.testing.assert_allclose(unclipped[:, 3:12], (inv @ r).reshape(-1, 9), atol=5e-7)
    np.testing.assert_allclose(
        unclipped[:, 12:15], np.einsum("bij,bj->bi", inv, vel - speed), atol=5e-7
    )
    np.testing.assert_array_equal(expected[:, 15:18], omega)
    np.testing.assert_array_equal(expected[:, 18:], prev)
    np.testing.assert_array_equal(expected[:, :3], np.clip(unclipped[:, :3], -0.5, 0.5))
    np.testing.assert_array_equal(expected[:, 12:15], np.clip(unclipped[:, 12:15], -1, 1))
    raw = jnp.array([[-1.5, -0.5, 0.5, 2.0]])
    np.testing.assert_array_equal(to_px4_motors(raw), [[0.0, 0.75, 1.0, 0.25]])


@pytest.mark.parametrize("ratio,clipped", [(1, True), (4, True), (5, False)])
def test_native_commits_and_previous_action_average(weights, ratio, clipped):
    p = dict(weights, output_bias=weights["output_bias"] + jnp.array([2.0, -2.0, 0.0, 0.0]))
    state = reset(p, (2,), previous_action=0.05)
    zero = jnp.zeros((2, 3))
    r = jnp.eye(3)
    known = state.hidden
    actions = [np.full((2, 4), 0.05, np.float32)]
    evaluate = jax.jit(step)
    for t in range(12):
        hist = np.mean(actions, axis=0)
        obs = observation(zero, r, zero, zero, zero, zero, 0.0, hist)
        candidate, expected = policy(p, known, obs)
        state, raw = evaluate(p, state, zero, r, zero, zero, zero, zero, 0.0, ratio, clipped)
        if not t % ratio:
            known = candidate
            actions = []
        actions.append(np.clip(np.asarray(raw), -1, 1) if clipped else np.asarray(raw))
        np.testing.assert_allclose(state.history, hist, atol=5e-7)
        np.testing.assert_allclose(state.hidden, known, atol=2e-6)
        np.testing.assert_allclose(state.previous_action, actions[-1], atol=1e-7)
        np.testing.assert_allclose(raw, expected, atol=2e-6)
        np.testing.assert_array_equal(state.phase, np.repeat((t + 1) % ratio, 2))
        np.testing.assert_array_equal(state.count, np.repeat(t % ratio, 2))


def test_gradients_through_native_commits_and_intermediate_history(weights):
    def objective(p, x):
        zero = jnp.zeros(3)

        def tick(s, _):
            ns, a = step(p, s, x, jnp.eye(3), zero, zero, zero, zero, 0.2, ratio=4)
            return ns, a

        _, series = jax.lax.scan(tick, reset(p), None, length=9)
        return series[-1] @ jnp.array([1.0, -0.2, 0.3, 0.4])

    x = jnp.array([0.18, -0.08, 0.225])
    dp, dx = jax.jit(jax.grad(objective, argnums=(0, 1)))(weights, x)
    assert all(bool(jnp.isfinite(v).all()) for v in dp.values())
    assert float(jnp.linalg.norm(dp["gru_weight_hh"])) > 1e-6
    assert float(jnp.linalg.norm(dp["initial_hidden"])) > 1e-6
    direction = jnp.array([0.31, 0.22, -0.11])
    eps = 1e-3
    central = (
        objective(weights, x + eps * direction) - objective(weights, x - eps * direction)
    ) / (2 * eps)
    np.testing.assert_allclose(dx @ direction, central, rtol=0.01, atol=2e-4)
