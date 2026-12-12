"""Gradient-path and time-index checks for the balloon ablation."""

import jax
import jax.numpy as jnp
import numpy as np
from train import jepa, read_config

from crazyflow.balloon.policy import apply_policy, init_policy


def test_jepa() -> None:
    """Predict a future latent from a current latent and the action actually issued."""
    cfg = read_config()[1]
    keys = jax.random.split(jax.random.key(42), 4)
    actor = init_policy(keys[0], cfg)
    predictor = [{"w": jax.random.normal(keys[1], (68, 64)) * 0.1, "b": jnp.zeros(64)}]
    data = {
        "observations": jax.random.normal(keys[2], (4, 3, 65)),
        "actions": jax.random.normal(keys[3], (4, 3, 4)),
    }
    _, mse = jepa(actor, predictor, data)
    z = apply_policy(actor[:-1], data["observations"])
    errors = []
    for t in range(len(z) - 1):
        inputs = jnp.concatenate((z[t], data["actions"][t]), -1)
        errors.append((apply_policy(predictor, inputs) - z[t + 1]) ** 2)
    np.testing.assert_allclose(mse, np.stack(errors).mean(), rtol=1e-5)

    grad = jax.grad(lambda a, p, x: jepa(a, p, x)[0], argnums=(0, 1, 2))
    ga, gp, gx = grad(actor, predictor, data)
    assert jnp.any(ga[0]["w"]) and jnp.any(gp[0]["w"])
    assert not any(jnp.any(v) for v in jax.tree.leaves([ga[-1], gx]))


if __name__ == "__main__":
    test_jepa()
    print("OK")
