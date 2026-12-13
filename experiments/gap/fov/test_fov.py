"""Check sensor geometry and parity of recurrent streaming inference and training."""

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from experiments.gap.followup import run
from experiments.gap.fov import native_fit, study
from experiments.gap.fov.infer import Controller
from zuanfeng import physics, policy, vision

HERE = Path(__file__).parent


def test_fixed_angular_footprint() -> None:
    """Verify the 44 by 26 pixel crop and reject brightness outside the sensor."""
    rng = np.random.default_rng(11)
    imgs = rng.uniform(size=(3, 60, 80, 3)).astype(np.float32)
    measured, touch, blank = study.crop(jnp.asarray(imgs), jnp.int32(87))
    expected = np.zeros_like(imgs)
    expected[:, 17:43, 18:62] = imgs[:, 17:43, 18:62]
    np.testing.assert_allclose(measured, vision.features(jnp.asarray(expected)), atol=1e-6)
    assert touch.all() and not blank.any()
    imgs[:, 17:43, 18:62] = 0
    measured, touch, blank = study.crop(jnp.asarray(imgs), jnp.int32(87))
    assert not touch.any() and blank.all()
    np.testing.assert_array_equal(measured, 0.0)


def test_teacher_replay_is_causal() -> None:
    """Check that the current crop is paired with the preceding expert state and command."""
    rng = np.random.default_rng(98)
    full, crop = rng.normal(size=(2, 20, 3, 8)).astype(np.float32)
    angles = rng.normal(size=(20, 3, 2)).astype(np.float32)
    x, y, h, u = native_fit.replay(run.teacher(), *[jnp.asarray(z) for z in (full, crop, angles)])
    assert x.shape == (20, 3, 128)
    np.testing.assert_array_equal(x[:, :, 120:], crop)
    np.testing.assert_array_equal(y, full)
    np.testing.assert_array_equal(x[1:, :, :96], h[:-1])
    np.testing.assert_array_equal(x[1:, :, 96:104], full[:-1])
    np.testing.assert_array_equal(x[1, :, 104:112], 0)
    np.testing.assert_allclose(x[1:, :, 116:120], 3 * (u[:-1] - physics.NEUTRAL), atol=1e-6)


@pytest.mark.parametrize("name", ["seed341-v", "seed351-h"])
def test_streaming_recurrence(name: str) -> None:
    """Compare NumPy commands and GRU state with JAX across consecutive gate changes."""
    actor = run.teacher()
    path = HERE / "weights" / (name + ".npz")
    model = Controller(name, path)
    params = {k: jnp.asarray(v) for k, v in model.p.items()}
    h, prev, older = run.empty(actor, 1)
    last = physics.NEUTRAL[None]
    rng = np.random.default_rng(15)
    for t, gate in enumerate([True, False, True, True, False, True]):
        q = jnp.asarray(rng.uniform(-0.3, 0.3, (1, 8)).astype(np.float32))
        a = jnp.asarray(rng.uniform(-0.15, 0.15, (1, 2)).astype(np.float32))
        u = model.step(q[0], *a[0], gate)
        obs = policy._inputs(q, a, last)
        if t and gate:
            z = study.inputs(h, prev, older, obs[:, 8:], q)
            obs = obs.at[:, :8].add(study.forward(params, z))
        last, h = policy._act(actor, obs, h)
        h, prev, older = run.next_history(h, obs, prev, t)
        np.testing.assert_allclose(u, last[0], atol=2e-5)
        np.testing.assert_allclose(model.net.h, h[0], atol=2e-5)


def test_no_pitch_keeps_yaw_and_roll() -> None:
    """Verify that removing pitch preserves the other two rotation factors."""
    from experiments.gap.fov.reference import no_pitch

    r, p, y = 0.7, 0.4, -0.1
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    np.testing.assert_allclose(no_pitch(rz @ ry @ rx), rz @ rx, atol=1e-6)


def test_prediction_gradients_and_no_action() -> None:
    """Check how gradient routing and action masking affect the corrector and predictor."""
    import jax

    from experiments.gap.fov import prediction

    actor = run.teacher()
    p = study.initialize(201, jnp.zeros(128), jnp.ones(128))
    head = prediction.head_init(201)
    x, y, h, u, later = tuple(
        jax.random.normal(jax.random.key(i), (4, d)) for i, d in enumerate([128, 8, 96, 4, 96])
    )
    rows = (x, y, h, u, later)

    def grad(mode: str) -> tuple[dict, tuple]:
        c = jnp.array(prediction.MODES[mode])
        return jax.grad(lambda v: prediction.loss(v, {}, actor, rows, c)[0])((p, head))

    ctrl, head_ctrl = grad("ctrl")
    vf, head_vf = grad("vf")
    v = jax.grad(lambda m: study.objective(m, actor, *rows[:4]) @ jnp.array(study.LOSSES["v"]))(p)
    for k in ctrl:
        np.testing.assert_allclose(ctrl[k], v[k], atol=1e-6)
    for a, b in zip(head_ctrl, head_vf, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-6)
    assert np.max(np.abs(vf["b2"] - ctrl["b2"])) > 1e-6
    no_action = grad("nof")[1][0]
    np.testing.assert_array_equal(no_action[-4:], 0)
    assert np.any(head_vf[0][-4:])


@pytest.mark.parametrize("d455,width", [(False, 40), (True, 87)])
def test_regain_requires_visible_gate(
    monkeypatch: pytest.MonkeyPatch, d455: bool, width: int
) -> None:
    """Require a full view after early clipping and before the delayed command deadline."""
    from experiments.gap.fov import reference

    # At tick 58, frame 6 is the last early frame and frame 8 the last useful command.
    # For these head-on poses the frame fits at 1 m and extends beyond the view at 8 cm.
    rot = np.broadcast_to(np.eye(3), (32, 128, 3, 3))
    eye = np.zeros((32, 128, 3))
    eye[..., 0] = -1.0
    eye[6:, 0, 0] = -0.08  # Clipping persists after the early window closes.
    eye[6:8, 1, 0] = -0.08  # A full view returns on the last usable frame.
    eye[6:9, 2, 0] = -0.08  # The first full view is one decision too late.
    eye[7, 3, 0] = -0.08  # No clipping during the early window.
    eye[4, 4, 0] = -0.08  # A full view returns within the early window.
    basis = np.broadcast_to(np.eye(3), (128, 3, 3))
    evidence = (rot, eye, basis, np.full(128, 58), np.ones(128, dtype=bool))
    monkeypatch.setattr(reference, "trace", lambda actor, key: evidence)
    result = reference.classify({}, 1, d455=d455)
    np.testing.assert_array_equal(result[f"w{width}-early"][:6], [1, 1, 1, 0, 1, 0])
    np.testing.assert_array_equal(result[f"w{width}-regain"][:6], [0, 1, 0, 0, 1, 0])
