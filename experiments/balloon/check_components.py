"""Check that prediction and feature spread have independent, additive gradients."""

import jax
import jax.numpy as jnp
import numpy as np
from crazyflow.balloon.policy import init_policy
from train import jepa, read_config


def test_components() -> None:
    """Test both isolated losses and match their sum against the original auxiliary."""
    cfg = read_config()[1]
    ka, kp, kx, ku = jax.random.split(jax.random.key(417), 4)
    actor = init_policy(ka, cfg)
    predictor = [{"w": jax.random.normal(kp, (68, 64)) * 0.1, "b": jnp.zeros(64)}]
    trajectory = {
        "observations": jax.random.normal(kx, (7, 8, 65)) * 0.1,
        "actions": jax.random.normal(ku, (7, 8, 4)),
    }

    def loss(a: list, p: list, coefficients: tuple) -> jax.Array:
        return jepa(a, p, trajectory, coefficients)[0]

    grad = jax.grad(loss, argnums=(0, 1))
    total, mse = jepa(actor, predictor, trajectory)
    pred, spread = (1.0, 0.0), (0.0, 1.0)
    np.testing.assert_allclose(loss(actor, predictor, pred), mse)
    np.testing.assert_allclose(loss(actor, predictor, spread), total - mse)
    ga, gp = grad(actor, predictor, spread)
    assert not any(jnp.any(v) for v in jax.tree.leaves(gp))
    assert jnp.any(ga[0]["w"])
    only_pred = grad(actor, predictor, pred)
    assert jnp.any(only_pred[1][0]["w"])
    combined = grad(actor, predictor, (1.0, 1.0))
    added = jax.tree.map(jnp.add, (ga, gp), only_pred)
    for actual, expected in zip(jax.tree.leaves(combined), jax.tree.leaves(added), strict=True):
        np.testing.assert_allclose(actual, expected, atol=1e-6)


if __name__ == "__main__":
    # Check algebra in float32 without reduced precision TensorFloat-32 products.
    with jax.default_matmul_precision("highest"):
        test_components()
    print("OK")
