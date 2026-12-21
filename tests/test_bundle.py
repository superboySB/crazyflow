"""Verify first-frame routing, physical scales and standalone expert extraction."""

import shutil
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from zuanfeng import bundle, deploy
from zuanfeng import physics as ph
from zuanfeng import policy as net


def _models(root: Path, *heads: str) -> list[Path]:
    models = []
    for i, head in enumerate(heads):
        params = net.init_rate(jax.random.key(80 + i))
        params["rate_b"] = jnp.array([0.22, -0.37, 0.08, -0.25 + 0.1 * i])
        params = {k.replace("rate_", head + "_"): v for k, v in params.items()}
        path = root / f"{head}{i}.npz"
        net.save(path, params)
        models.append(path)
    return models


def _image(tilt: float) -> np.ndarray:
    """Draw an illuminated outline on black without simulator state."""
    image = np.zeros((480, 640, 3), np.uint8)
    z, y = np.ogrid[-240:240, -320:320]
    s, c = np.sin(np.deg2rad(tilt)), np.cos(np.deg2rad(tilt))
    u, v = np.abs(c * y + s * z), np.abs(c * z - s * y)
    image[(u <= 82) & (v <= 21) & ((u >= 78) | (v >= 17))] = [38, 230, 255]
    return image


def test_exact_boundaries_select_upper_interval_in_both_backends() -> None:
    cuts = np.array([20, 55, 70], np.float32)
    angle = np.deg2rad(np.array([0, 19.99, -20, 54.99, 55, -70], np.float32))
    q = np.zeros((len(angle), 8), np.float32)
    q[:, 5] = 0.65 * np.cos(2 * angle)
    q[:, 6] = 0.65 * np.sin(2 * angle)
    q[:, 7] = 1
    rp = np.zeros((len(angle), 2), np.float32)
    expected = [0, 0, 1, 1, 2, 3]
    np.testing.assert_array_equal(deploy.route_index(q, rp, cuts), expected)
    choose = jax.jit(lambda x, a: deploy.route_index(x, a, cuts, jnp))
    np.testing.assert_array_equal(choose(q, rp), expected)


@pytest.mark.parametrize(
    ("heads", "thresholds", "angles", "control"),
    [
        (("rate", "rate10"), [45], [7, -69], "rate-multi"),
        (("out", "wide", "acro", "wide"), [20, 42, 60], [0, 31, -50, 70], "attitude-multi"),
    ],
)
def test_expert_is_latched_per_stream_and_matches_single_actor(
    tmp_path: Path, heads: tuple[str, ...], thresholds: list[int], angles: list[int], control: str
) -> None:
    models = _models(tmp_path, *heads)
    path = tmp_path / "bundle.npz"
    net.save(path, bundle.combine(models, thresholds))
    params = net.load_policy(path)
    assert net.control_name(params) == control
    assert net.is_rate(params) == (control == "rate-multi")
    singles = [deploy.RGBPolicy(m) for m in models]
    group = [deploy.RGBPolicy(path) for _ in models]
    assert all(p.control == control and p.rate == net.is_rate(params) for p in group)
    predict = jax.jit(net.visual_step)
    history = net.empty_history(params, len(models))
    previous = jnp.broadcast_to(ph.NEUTRAL, (len(models), 4))
    black = np.zeros((480, 640, 3), np.uint8)
    first = [_image(angle) for angle in angles]
    # Later views move to opposite angle intervals or disappear entirely.
    for step, frames in enumerate((first, first[::-1], [black] * len(models), first)):
        rp = np.tile(np.array([0.05 * step, -0.04 * step], np.float32), (len(models), 1))
        q = np.stack([deploy.encode(frame, a) for frame, a in zip(frames, rp, strict=True)])
        previous, history = predict(params, q, rp, previous, history)
        for i, frame in enumerate(frames):
            u = group[i].predict(frame, *rp[i])
            assert group[i].expert_index == i
            np.testing.assert_array_equal(u, singles[i].predict(frame, *rp[i]))
            np.testing.assert_allclose(previous[i], u, rtol=0, atol=3e-6)

    actor = group[-1]
    actor.reset()
    assert actor.expert_index is None
    with pytest.raises(ValueError, match="uint8 RGB"):
        actor.predict(black[..., 0], 0, 0)
    assert actor.expert_index is None
    actor.predict(black, 0, 0)
    actor.predict(first[-1], 0, 0)
    assert actor.expert_index == 0


def test_cli_extract_preserves_weights_and_deploy_is_self_contained(tmp_path: Path) -> None:
    models = _models(tmp_path, "rate10", "rate", "rate10")
    path, single = tmp_path / "bundle.npz", tmp_path / "single.npz"
    cli = [sys.executable, "-m", "zuanfeng.bundle"]
    subprocess.run(
        [*cli, "--output", path, "--thresholds", "45", "55", "--models", *models], check=True
    )
    subprocess.run([*cli, "--extract", path, "--index", "1", "--output", single], check=True)
    with np.load(single) as actual, np.load(models[1]) as expected:
        assert set(actual) == set(expected)
        for name in expected:
            np.testing.assert_array_equal(actual[name], expected[name])
    shutil.copy(deploy.__file__, tmp_path / "deploy.py")
    script = """
import sys
sys.path.insert(0, ".")
import numpy as np
from deploy import RGBPolicy
actor = RGBPolicy("bundle.npz")
u = actor.predict(np.zeros((480, 640, 3), np.uint8), 0., 0.)
assert actor.rate and actor.expert_index == 0 and np.isfinite(u).all()
assert not {"jax", "mujoco", "crazyflow", "zuanfeng"} & sys.modules.keys()
"""
    subprocess.run([sys.executable, "-I", "-c", script], cwd=tmp_path, check=True)


def test_invalid_bundles_are_rejected_on_pack_and_load(tmp_path: Path) -> None:
    models = _models(tmp_path, "rate", "rate10", "rate", "acro")
    with pytest.raises(ValueError, match="mix"):
        bundle.combine(models, [10, 20, 50])
    for bad in ([], [35], [0, 42], [25, 90], [50, 40], [42, 42], [20, np.nan]):
        with pytest.raises(ValueError, match="thresholds"):
            bundle.combine(models[:3], bad)
    path = tmp_path / "bad.npz"
    params = bundle.combine(models[:2], [30])
    np.savez(path, kind="rgb_multi", **params)
    with pytest.raises(ValueError, match="index"):
        bundle.extract(path, -1)
    with pytest.raises(ValueError, match="Extract"):
        bundle.combine([models[0], path], [30])
    params["expert1_rate10_b"] = np.full(4, np.nan)
    np.savez(path, kind="rgb_multi", **params)
    with pytest.raises(ValueError, match="Nonfinite"):
        deploy.RGBPolicy(path)
    with pytest.raises(ValueError, match="Nonfinite"):
        net.load_policy(path)


@pytest.mark.parametrize("original", ["policy", "comparison"])
def test_replacing_final_expert_preserves_other_experts(original: str, tmp_path: Path) -> None:
    """Replace a single head with a deterministic perturbation and repack the policy."""
    source = Path("assets") / f"{original}.npz"
    base = deploy._load(source)
    paths = []
    for index in range(4):
        model = bundle.extract(source, index)
        if index == 3:
            key = next(k for k, v in model.items() if v.ndim == 2)
            model[key] = model[key] + np.float32(0.001)
        paths.append(tmp_path / f"expert-{index}.npz")
        net.save(paths[-1], model)
    updated = bundle.combine(paths, [35, 50, 59])
    assert deploy.control_name(base) == deploy.control_name(updated)
    np.testing.assert_array_equal(base["thresholds"], [35, 50, 59])
    np.testing.assert_array_equal(base["thresholds"], updated["thresholds"])
    for i, (before, after) in enumerate(
        zip(deploy.experts(base), deploy.experts(updated), strict=True)
    ):
        assert before.keys() == after.keys()
        changed = any(not np.array_equal(before[k], after[k]) for k in before)
        assert changed == (i == 3)
