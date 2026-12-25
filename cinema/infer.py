"""Single 50 Hz policy call and logged-observation action parity check, without integration."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import amp, policy
from . import physics as ph
from .evaluate import digest


@jax.jit
def command(params, state, desired, target, obstacles, memory=None, residual=None):
    """Accept [B,13], [B,17], [B,3], [B,N,3]. Carry returned memory until reset."""
    relative = target - state[:, :3]
    if memory is None:
        prev = jnp.broadcast_to(ph.HOVER, (len(state), 4))
        history = jnp.tile(relative[:, None], (1, 4, 1))
    else:
        prev, old = memory
        history = jnp.concatenate([relative[:, None], old[:, :3]], 1)
    u = policy.act(params, state, prev, desired, relative, history[:, 1])
    if residual is not None:
        u = amp.inference(residual, state, prev, history, obstacles, u)
    return u, (u, history)


def check(path, models):
    with np.load(path, allow_pickle=False) as data:
        available = {digest(f): f for f in models.glob("*/*.npz")}
        weights = available[str(data["tracker_sha256"])]
        params = policy.load(weights)
        if bool(data["control"]):
            params["w3"] = params["w3"] * 0
            params["b3"] = params["b3"] * 0
        extra = str(data["residual_sha256"])
        residual = amp.load(available[extra], str(data["style"]), weights) if extra else None
        n = int(data["valid"].sum()) - 1
        if n < 1:
            raise ValueError("no executed actions in episode")
        obs = jnp.asarray(data["obstacles"][None])
        states = jnp.asarray(data["x"][:n, None, :13])
        ref = jnp.asarray(data["desired"][:n, None])
        target = jnp.asarray(data["target"][:n, None])
        # Replay the exact previous action and position packets from the log.
        prev = jnp.concatenate([ph.HOVER[None], jnp.asarray(data["u"][: n - 1])])
        rel = target[:, 0] - states[:, 0, :3]
        indices = jnp.maximum(jnp.arange(n)[:, None] - jnp.arange(1, 5), 0)
        hist = rel[indices]

        def predict(x, r, g, u, h):
            return command(params, x, r, g, obs, (u, h), residual)[0]

        result = np.asarray(jax.vmap(predict)(states, ref, target, prev[:, None], hist[:, None]))[
            :, 0
        ]
        expected = data["u"][:n]
        np.testing.assert_allclose(result, expected, atol=5e-5, rtol=1e-5)
        return n, float(np.max(abs(result - expected)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("episodes", type=Path, nargs="+")
    ap.add_argument("--models", type=Path, default=Path("assets/models"))
    args = ap.parse_args()
    for file in args.episodes:
        n, err = check(file, args.models)
        print(f"{file}  {n} commands  max absolute error {err:.3g}")


if __name__ == "__main__":
    main()
