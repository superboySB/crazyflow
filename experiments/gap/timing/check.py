"""Check geometry, expert routing, original rollout parity and command timing on CPU."""

import jax
import jax.numpy as jnp
import numpy as np

from experiments.gap.followup.run import load
from zuanfeng import physics as ph
from zuanfeng import policy, rollout, task, vision

from .flight import BANDS, HERE, HF, MODEL, SEED, VF, WEIGHTS, fly, outside


def latency() -> None:
    """Use a counterfactual command to check the earliest changed state component."""
    assert (ph.TICKS, ph.DELAY, task.N) == (6, 4, 32)
    scene = task.sample(jax.random.key(SEED), 8)
    u = jnp.broadcast_to(ph.NEUTRAL, (8, 4))
    motion = jax.jit(ph.step)
    base = motion(scene.initial, u, u, scene.disturbances[0])[1]
    change = u + jnp.array([0.1, 0.1, 0.8, 0.1])
    alt = motion(scene.initial, u, change, scene.disturbances[0])[1]
    np.testing.assert_array_equal(base[:4], alt[:4])
    np.testing.assert_array_equal(base[:5, :, :3], alt[:5, :, :3])
    for span, expected in [(slice(3, 7), 5), (slice(0, 3), 6), (slice(13, 17), 5)]:
        delta = np.any(np.asarray(base[:, :, span]) != np.asarray(alt[:, :, span]), axis=-1)
        np.testing.assert_array_equal(delta.argmax(0) + 1, np.full(8, expected))
    print("Tick 5 changes attitude and motor RPM. Tick 6 changes position.")


def check_geometry() -> None:
    """Check horizontal and vertical clipping and the analytic depth clamp."""
    assert vision.HFOV_DEG == 120
    np.testing.assert_allclose([HF, VF], [np.sqrt(3), np.sqrt(3) * 0.75])
    rays = np.array(
        [[[1.0, HF, VF]], [[1.0, -HF - 0.01, 0]], [[1.0, 0, -VF - 0.01]], [[0.01, 0.05, 0.0]]]
    )
    h, v = outside(rays)
    np.testing.assert_array_equal(h, [False, True, False, True])
    np.testing.assert_array_equal(v, [False, False, True, False])
    assert not outside(rays, clamp=True)[0][-1]


def check_rollout() -> None:
    """Compare uninterrupted camera flights against the project's original implementation."""
    reference = jax.jit(rollout.rollout)
    actor = policy.load_policy(MODEL)
    params = load(WEIGHTS / "seed911-weight10.npz")
    with np.load(HERE.parent / "followup/evidence/specialist.npz") as packed:
        for k, w in params[0].items():
            np.testing.assert_array_equal(w, packed[k])
        np.testing.assert_array_equal(params[1][0], packed["mean"])
        np.testing.assert_array_equal(params[1][1], packed["scale"])
        for k, w in actor.items():
            if k.startswith("expert3_"):
                np.testing.assert_array_equal(w, packed[k.removeprefix("expert3_")])
    for band, (lo, hi) in BANDS.items():
        s = task.sample(jax.random.key(SEED), 8, min_roll=lo, max_roll=hi)
        trace = reference(actor, s)
        result = fly(actor, *params, s, jnp.asarray(0))
        actual = np.asarray(result["states"])
        expected = np.asarray(trace.ticks).reshape(actual.shape)
        np.testing.assert_array_equal(result["success"], task.assess(trace.ticks, s)["success"])
        np.testing.assert_array_equal(result["route"], np.full(8, 0 if band == "normal" else 3))
        print(
            band, "max position error", float(np.max(np.abs(actual[:, :, :3] - expected[:, :, :3])))
        )
        np.testing.assert_allclose(actual[:, :, :3], expected[:, :, :3], atol=1e-4)


if __name__ == "__main__":
    latency()
    check_geometry()
    check_rollout()
