"""Check the camera mask, original rollout, online inference and auxiliary gradient paths."""

import argparse

import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments.gap.run import SOURCE, scene
from zuanfeng import bundle, physics, policy, vision
from zuanfeng.rollout import rollout

from .infer import act
from .study import ARMS, ROI, auxiliary, observe, record, trainer


def main() -> None:
    """Compare against the reference physics and isolate every auxiliary gradient."""
    mask = np.zeros((60, 80), bool)
    mask[17:43, 18:62] = True
    np.testing.assert_array_equal(ROI, mask)
    actor = jax.tree.map(jnp.asarray, bundle.extract(SOURCE, 3))
    assert policy.head_name(actor) == "acro"
    assert actor["recurrent_w"].shape == (96, 288)
    sample = scene(jax.random.key(458392), 8, False)
    reference = jax.jit(rollout)(actor, sample)
    replay = jax.jit(record)
    wide_trace = replay(actor, sample, jnp.bool_(True))[0]
    np.testing.assert_allclose(wide_trace.ticks, reference.ticks, rtol=1e-5, atol=1e-5)
    _, obs, wide, cut, cmd = replay(actor, sample, jnp.bool_(False))
    x = sample.initial
    rgb = vision.render(
        x[:, :3], physics.rotation(x), sample.roll, sample.half, sample.sensor_keys[0]
    )
    q = observe(rgb)[0]
    np.testing.assert_allclose(
        q, vision.features(jnp.where(mask[None, ..., None], rgb, 0.0)), atol=1e-6
    )
    previous = jnp.broadcast_to(physics.NEUTRAL, (len(x), 4))
    h = policy.empty_history(actor, len(x))
    u, h = act(actor, rgb, physics.angles(x), previous, h)
    np.testing.assert_allclose(u, cmd[0], atol=2e-5)
    corrupted = jnp.where(mask[None, ..., None], rgb, 1.0 - rgb)
    alt = act(actor, corrupted, physics.angles(x), previous, policy.empty_history(actor, len(x)))
    np.testing.assert_array_equal(alt[0], u)
    np.testing.assert_array_equal(alt[1], h)
    cfg = argparse.Namespace(steps=1600, lr=2.7e-5, batch=64)
    init, _ = trainer(cfg)
    head = init(actor, 1811)[3]
    grad = jax.jit(jax.grad(auxiliary, argnums=(0, 1, 2, 3, 4, 6), has_aux=True))
    original = None
    for name in ["bptt", "h10", "f10"]:
        (student, predictor, *blocked), metrics = grad(
            actor, head, actor, obs, wide, cut, cmd, jnp.array(ARMS[name])
        )
        assert float(optax.global_norm(blocked)) == 0.0
        assert float(optax.global_norm(predictor)) > 0.0
        if name == "bptt":
            original = predictor
            assert float(optax.global_norm(student)) == 0.0
        else:
            assert float(optax.global_norm(student)) > 0.0
            for a, b in zip(original, predictor, strict=True):
                np.testing.assert_array_equal(a, b)
        assert all(
            (v == 0).all() for k, v in student.items() if k.startswith(("acro", "hidden", "fuse"))
        )
        print(
            name,
            "frozen inputs and labels, aux encoder norm",
            float(optax.global_norm(student)),
            "aux head norm",
            float(optax.global_norm(predictor)),
            "cropped fraction",
            float(metrics[-1]),
        )
    print("PASS")


if __name__ == "__main__":
    main()
