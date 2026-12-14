"""Check exclusion of action records, BC gradient isolation and checkpoint roundtrips."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from policy import Params, action, encode, initialize, load, loss, split_history


def verify_observation(width: int) -> None:
    """Test the channel split and gradient independence from the next frame under BC."""
    rng = np.random.default_rng(723)
    x = rng.standard_normal((10, width)).astype(np.float32)
    idx = (
        list(range(37, 57))
        if width == 65
        else [28 * t + i for t in range(10) for i in range(20, 24)]
    )
    obs, hist = split_history(x)
    np.testing.assert_array_equal(hist, x[:, idx])
    np.testing.assert_array_equal(obs, np.delete(x, idx, axis=1))
    alt = x.copy()
    alt[:, idx] = 0.0
    p = initialize(732, width)
    np.testing.assert_array_equal(encode(p, x)[0], encode(p, alt)[0])
    u = rng.standard_normal((10, 4)).astype(np.float32)
    nxt = rng.standard_normal((10, width)).astype(np.float32)

    def objective(p: Params, future: np.ndarray) -> jax.Array:
        return loss(p, x, u, future, jnp.array([1.0, 0.0, 0.0, 0.0]))[0]

    g1, g2 = [jax.grad(objective)(p, future) for future in (nxt, nxt[::-1])]
    for a, b in zip(jax.tree.leaves(g1), jax.tree.leaves(g2), strict=True):
        np.testing.assert_array_equal(a, b)
    print(width, "causal split and BC gradient OK")


def replay(root: Path) -> None:
    """Compare every exported student's commands with its saved test packet."""
    for name in ["balloon", "ppo", "appo"]:
        errors = []
        for path in sorted(root.glob(f"*/{name}/[0-9]*-*.npz")):
            p = load(path)
            with np.load(path) as packet:
                err = np.abs(np.asarray(action(p, packet["x"])) - packet["u"])
                errors.append(float(err.max()))
        if errors:
            print(name, len(errors), "max replay |Δu|", max(errors))
            assert np.isfinite(errors).all() and max(errors) < 0.005


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", type=Path, default=Path("/code/evidence"))
    args = parser.parse_args()
    verify_observation(65)
    verify_observation(344)
    replay(args.root)
