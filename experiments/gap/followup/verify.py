"""Redaction, command/history indexing, and standalone NumPy deployment tests."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from zuanfeng import deploy, physics, policy, task, vision

from . import infer, robust, run
from .pack import pack


@jax.jit
def simulate(actor, p, norm, key):
    s = run.scene(key, 128, False)
    missing = run.missing_frames(jax.random.split(key, 3)[1], 128)

    def step(carry, i):
        x, last, hist = carry
        rgb = vision.render(x[:, :3], physics.rotation(x), s.roll, s.half, s.sensor_keys[i])
        rp = physics.angles(x)
        obs = policy._inputs(vision.features(rgb), rp, last)
        blocked = obs.at[:, :8].set(jnp.where(missing[i, :, None], jnp.nan, obs[:, :8]))
        u, h, inp = run.observe(actor, p, norm, *hist, blocked, missing[i])
        y, _ = physics.step(x, last, u, s.disturbances[i])
        return (y, u, run.next_history(h, inp, hist[1], i)), (
            rgb[0],
            rp[0],
            obs[0],
            u[0],
            h[0],
            ~missing[i, 0],
        )

    init = (s.initial, jnp.broadcast_to(physics.NEUTRAL, (128, 4)), run.empty(actor, 128))
    return jax.lax.scan(step, init, jnp.arange(task.N))[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    packed = args.output / "specialist.npz"
    pack(args.source, packed)
    actor = run.teacher()
    p, norm = run.load(args.source)
    model = infer.Specialist(packed)
    try:
        model.predict(None, 0.0, 0.0)
        raise AssertionError("unobserved first frame")
    except ValueError:
        pass
    key = jax.random.key(451921)
    rgb, rp, observed, u, h, valid = jax.device_get(simulate(actor, p, norm, key))
    np.testing.assert_allclose(observed[1:, 10:], (u[:-1] - infer.NEUTRAL) * 3, atol=2e-6)
    np.testing.assert_array_equal(observed[0, 10:], np.zeros(4))
    np.testing.assert_allclose(
        observed[valid, :8], np.array([infer.moments(v) for v in rgb[valid]]), atol=0.0002
    )
    supplied = rgb.copy()
    supplied[~valid] = 0.0
    np.savez_compressed(args.output / "example.npz", rgb=supplied, angles=rp, valid=valid)
    predicted, hidden = [], []
    for t in range(task.N):
        predicted.append(model.predict(supplied[t] if valid[t] else None, *rp[t]))
        hidden.append(model.h.copy())
    err = np.abs(u - np.asarray(predicted))
    state_err = np.abs(h - np.asarray(hidden))
    model.reset()
    np.testing.assert_array_equal(predicted[0], model.predict(supplied[0], *rp[0]))
    print("max error commands", np.max(err), "hidden", np.max(state_err))
    # Compare independent NumPy and upstream NumPy GRU steps on the same
    # corrected history. Accumulated GPU error is reported separately below.
    vanilla = deploy.experts(deploy._load(run.SOURCE))[3]
    model.reset()
    for t in range(task.N):
        old = model.h.copy()
        actual = model.predict(supplied[t] if valid[t] else None, *rp[t])
        expected, state = deploy._gru(vanilla, model.prev, old)
        np.testing.assert_allclose(actual, expected, atol=1e-6)
        np.testing.assert_allclose(model.h, state, atol=1e-6)

    # Replay the same observation stream in JAX with float32 matmul instead
    # of the GPU's default precision. Keep the ordinary defaults for scoring.
    def step(hist, i):
        mem, last = hist
        obs = policy._inputs(jnp.asarray(observed)[i, None, :8], jnp.asarray(rp)[i, None], last)
        u0, h0, inp = run.observe(actor, p, norm, *mem, obs, ~jnp.asarray(valid)[i, None])
        return (run.next_history(h0, inp, mem[1], i), u0), (u0[0], h0[0])

    with jax.default_matmul_precision("highest"):
        init = run.empty(actor, 1), physics.NEUTRAL[None]
        _, (high_u, high_h) = jax.lax.scan(step, init, jnp.arange(task.N))
    model.reset()
    exact, exact_hidden = [], []
    for t in range(task.N):
        exact.append(model.predict_moments(observed[t, :8] if valid[t] else None, *rp[t]))
        exact_hidden.append(model.h)
    high_err = float(np.max(np.abs(np.asarray(high_u) - exact)))
    high_h_err = float(np.max(np.abs(np.asarray(high_h) - exact_hidden)))
    print("same moments, float32", high_err, high_h_err)
    np.testing.assert_allclose(high_u, exact, atol=0.0001)
    np.testing.assert_allclose(high_h, exact_hidden, atol=0.0001)
    # A forced redaction of the missing sensor packet must have no effect.
    n = 128
    hist = run.empty(actor, n)
    obs = jax.random.normal(jax.random.key(9), (n, 14))
    blocked = obs.at[:, :8].set(jnp.nan)
    miss = jnp.ones(n, dtype=bool)
    args0 = actor, p, norm, *hist
    for a, b in zip(
        run.observe(*args0, obs, miss), run.observe(*args0, blocked, miss), strict=True
    ):
        assert np.isfinite(a).all()
        np.testing.assert_array_equal(a, b)
    # Compare both evaluators under redaction at the originally reported scene keys.
    matches, n = 0, 0
    for i in range(32):
        key = jax.random.key(481144 + i)
        a = run.evaluate(actor, p, norm, key)
        b = robust.evaluate(actor, p, norm, key, jnp.int32(1), jnp.bool_(False))
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[2], b[2])
        matches += int(a[0].sum())
        n += len(a[0])
    row = dict(
        camera_frames=int(valid.sum()),
        drops=int((~valid).sum()),
        max_action_error=float(err.max()),
        max_gru_error=float(state_err.max()),
        redacted_successes=matches,
        n=n,
        high_action_error=high_err,
        high_gru_error=high_h_err,
    )
    print(json.dumps(row))
    (args.output / "verification.json").write_text(json.dumps(row, indent=2) + "\n")


if __name__ == "__main__":
    main()
