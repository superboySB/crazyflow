"""Check that only the command interface changes between attitude and rate control."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from zuanfeng import physics as ph
from zuanfeng import policy as net
from zuanfeng import task
from zuanfeng.deploy import RGBPolicy


def test_rate_bypasses_only_attitude_loop() -> None:
    s = task.sample(jax.random.key(575), 64)
    u = jax.random.uniform(jax.random.key(123), (64, 4)) - 0.5 + net.OFFSET
    x = ph.step(s.initial, u, u, s.disturbances[0])[0]
    err = (u[:, :2] - ph.angles(x) + jnp.pi) % (2 * jnp.pi) - jnp.pi
    rates = u.at[:, :2].set(20 * err - 0.5 * x[:, 10:12])
    d = s.disturbances[1, 0]
    # A matched angular velocity target must yield identical motor targets and a matching tick.
    np.testing.assert_array_equal(
        ph.controller(x, u, d[:, :1]), ph.controller(x, rates, d[:, :1], rate=True)
    )
    np.testing.assert_array_equal(ph.tick(x, u, d), ph.tick(x, rates, d, rate=True))
    advance = jax.jit(lambda command: ph.step(x, u, command, s.disturbances[1], rate=True))
    _, a = advance(rates)
    _, b = advance(u)
    np.testing.assert_array_equal(a[: ph.DELAY], b[: ph.DELAY])
    assert np.any(a[ph.DELAY :, :, 13:] != b[ph.DELAY :, :, 13:])


def test_matched_roll_sweep_keeps_all_disturbances() -> None:
    key = jax.random.key(153)
    default = task.sample(key, 512)
    stress = task.sample(key, 512, min_roll=30, max_roll=40)
    for name in ("initial", "half", "disturbances"):
        np.testing.assert_array_equal(getattr(default, name), getattr(stress, name))
    np.testing.assert_array_equal(jnp.sign(default.roll), jnp.sign(stress.roll))
    np.testing.assert_allclose(
        jnp.abs(jnp.rad2deg(stress.roll)), 30 + jnp.abs(jnp.rad2deg(default.roll)) / 3, atol=1.0e-5
    )


def _attitude() -> net.Params:
    p = net.init_rate(jax.random.key(755))
    return {k.replace("rate_", "out_"): v for k, v in p.items()}


@pytest.mark.parametrize("mode", ["attitude", "attitude50", "attitude80", "rate", "rate10"])
def test_checkpoint_dispatch_and_numpy_match(mode: str, tmp_path: Path) -> None:
    p = _attitude()
    if mode == "attitude50":
        p = net.widen_attitude(p)
    if mode == "attitude80":
        p = net.widen_attitude(net.widen_attitude(p), 80)
    if mode in ("rate", "rate10"):
        p = net.init_rate(jax.random.key(755))
        if mode == "rate10":
            p = net.widen_rate(p)
        with pytest.raises(ValueError):
            net.widen_attitude(p)
    path = tmp_path / "actor.npz"
    net.save(path, p)
    p = net.load_policy(path)
    a = RGBPolicy(path)
    assert net.control_name(p) == a.control == mode
    assert a.rate == mode.startswith("rate")
    prev, hist = ph.NEUTRAL[None], net.empty_history(p, 1)
    rgb = np.zeros((480, 640, 3), np.uint8)
    for i in range(8):
        rp = jnp.array([[i * 0.06, -i * 0.04]])
        prev, hist = net.visual_step(p, jnp.zeros((1, 8)), rp, prev, hist)
        u = a.predict(rgb, *np.asarray(rp[0]))
        np.testing.assert_allclose(prev[0], u, atol=3.0e-6, rtol=0)
        assert 0 <= u[3] <= 1.0


def test_wide_head_matches_small_signal_gain() -> None:
    p = _attitude()
    wide = net.widen_attitude(p)
    assert "wide_w" not in p
    np.testing.assert_allclose(wide["wide_w"][:, :2], p["out_w"][:, :2] * 0.6)
    np.testing.assert_array_equal(wide["wide_w"][:, 2:], p["out_w"][:, 2:])
    np.testing.assert_allclose(net.WIDE_SCALE[:2] * 0.6, net.SCALE[:2])


@pytest.mark.parametrize(
    "head, cap", [("wide", np.pi / 6), ("acro", np.deg2rad(50)), ("rate10", 6.0)]
)
def test_frozen_policy_clamp_applies_only_to_first_two_axes(head: str, cap: float) -> None:
    from zuanfeng import camera

    if head == "rate10":
        p = net.widen_rate(net.init_rate(jax.random.key(44)))
    else:
        p = net.widen_attitude(_attitude(), 50 if head == "wide" else 80)
    p[head + "_b"] = jnp.array([4.0, -4.0, 0.2, 0.15])
    s = task.sample(jax.random.key(42), 3)
    args = (
        p,
        s.initial,
        net.empty_history(p, 3),
        jnp.broadcast_to(ph.NEUTRAL, (3, 4)),
        jnp.zeros((3, 8)),
        ph.angles(s.initial),
        s.disturbances[0],
    )
    full = camera.advance(*args)
    capped = camera.advance(*args, command_cap=cap)
    np.testing.assert_allclose(np.abs(capped[2][:, :2]), cap, rtol=1e-6)
    assert np.all(np.abs(full[2][:, :2]) > cap)
    np.testing.assert_array_equal(capped[2][:, 2:], full[2][:, 2:])
    np.testing.assert_array_equal(capped[3][: ph.DELAY], full[3][: ph.DELAY])
    assert np.any(capped[3][ph.DELAY :] != full[3][ph.DELAY :])
    with pytest.raises(ValueError, match="attitude50"):
        camera.fly(net.init_rate(jax.random.key(42)), s, clamp_30=True)


def test_contact_diagnostics_distinguish_offset_projection_and_combined_error() -> None:
    from zuanfeng.evaluate import metrics

    s = task.sample(jax.random.key(17), 5, roll=0.0, offset=(0.0, 0.0))
    x = s.initial.at[:, 0].set(0).at[1, 1].set(0.07).at[2, 2].set(0.01).at[4, 2].set(0.004)
    half_roll = jnp.deg2rad(jnp.array([0.0, 0.0, 0.0, 8.0, 3.5])) / 2
    x = x.at[:, 3].set(jnp.sin(half_roll)).at[:, 6].set(jnp.cos(half_roll))
    data = metrics(x[None, None], s)
    np.testing.assert_array_equal(data["wide_hit"], [0, 1, 0, 0, 0])
    np.testing.assert_array_equal(data["narrow_hit"], [0, 0, 1, 1, 1])
    np.testing.assert_array_equal(data["narrow_tilt_exceeds"], [0, 0, 0, 1, 0])
    np.testing.assert_array_equal(data["narrow_offset_exceeds"], [0, 0, 1, 0, 0])
    np.testing.assert_array_equal(data["wide_hit"] | data["narrow_hit"], data["collision"])
