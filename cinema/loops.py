"""Solve variable-speed maneuvers by direct shooting through all four Crazyflow rotors."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from . import physics as ph

N = 100
T = N * ph.DT


def solve(iterations=550):
    # XZ pitch loop vs. YZ roll with axial travel. Both start and finish upright.
    a = jnp.linspace(0.0, 1.0, 6)
    f = jnp.repeat(jnp.arange(2), 6)
    b = len(f)
    r = jnp.tile(0.56 + 0.24 * a, 2)
    tangential = jnp.tile(1.4 + 0.65 * a, 2)
    vx = jnp.where(f, 0.56 + 0.42 * jnp.tile(a, 2), tangential)
    vy = tangential * f
    v0 = jnp.stack((vx, vy, f * 0.0), -1)
    q0 = jnp.broadcast_to(jnp.array([0.0, 0.0, 0.0, 1.0]), (b, 4))
    x0 = jnp.concatenate(
        [
            jnp.zeros((b, 3)),
            q0,
            v0,
            jnp.zeros((b, 3)),
            jnp.full((b, 4), ph.rpm(ph.MASS * 9.81 / 4)),
        ],
        -1,
    )
    t = jnp.arange(1, N + 1)[:, None] / N
    angle = 2 * jnp.pi * t
    path = jnp.stack(
        [
            jnp.where(f, vx * T * t, r * jnp.sin(angle)),
            f * r * jnp.sin(angle),
            r * (1 - jnp.cos(angle)),
        ],
        -1,
    )
    # Attitude rotates fastest near the apex. The reference angle is a soft guide.
    turn = angle - 0.86 * jnp.sin(angle)
    axis = jnp.stack([f, f - 1, f * 0], -1)
    guide_q = jnp.concatenate(
        [axis * jnp.sin(turn / 2)[..., None], jnp.cos(turn / 2)[..., None] + f[:, None] * 0], -1
    )
    domain = jnp.tile(jnp.array([1.0, 0.0, 0.0, 0.0]), (b, 1))

    def simulate(raw):
        actions = jnp.clip(
            ph.HOVER + raw.reshape(N, b, 4) * jnp.array([6.0, 5.0, 5.0, 3.0]), ph.LOW, ph.HIGH
        )

        def body(x, u):
            y, _ = ph.step(x, u, domain)
            return y, y

        return jax.lax.scan(body, x0, actions)[1], actions

    def objective(raw):
        x, u = simulate(raw)
        end = x[-1]

        def sq(y):
            return jnp.sum(y**2, -1)

        pos = sq(x[:, :, :3] - path)
        rot = sq(x[:, :, 3:7] - guide_q)
        rate = sq(x[:, :, 10:13])
        du = sq(jnp.diff(u, axis=0))
        return (
            jnp.sum((14 * pos + 4 * rot + 0.009 * rate + 0.001 * sq(u - ph.HOVER)) / N)
            + 0.13 * jnp.sum(du) / N
            + jnp.sum(
                35 * pos[-1]
                + 12 * rot[-1]
                + 5 * sq(end[:, 7:10] - v0)
                + 0.45 * rate[-1]
                + 0.003 * sq(u[-1] - ph.HOVER)
            )
        )

    derivative = jax.jit(jax.value_and_grad(objective))

    def fg(z):
        val, g = derivative(jnp.array(z, dtype=jnp.float32))
        return float(val), np.asarray(g, dtype=float)

    start = jnp.concatenate(
        [
            ((2.0 - 4 * jnp.exp(-(((t - 0.41) / 0.16) ** 2))) + f * 0)[..., None] * 0.57,
            axis * (0.66 - 0.66 * jnp.cos(angle - 0.3))[..., None],
        ],
        -1,
    )
    bounds = [(-1.26, 1.36), (-2.25, 2.25), (-2.25, 2.25), (-1.7, 1.7)] * (N * b)
    sol = minimize(
        fg,
        np.array(start, dtype=float).ravel(),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": iterations, "ftol": 1e-11, "maxcor": 30},
    )
    x, u = simulate(jnp.array(sol.x, dtype=jnp.float32))
    print(sol.nit, sol.fun, sol.message)
    return np.asarray(jnp.concatenate([x0[None], x])), np.asarray(u)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--iterations", type=int, default=550)
    ap.add_argument("--out", type=Path, default=Path("outputs/loops.npz"))
    args = ap.parse_args()
    x, u = solve(args.iterations)
    for i in range(x.shape[1]):
        y = x[:, i]
        print(
            i,
            "end",
            y[-1, :13].round(3),
            "span",
            np.ptp(y[:, :3], axis=0).round(3),
            "minZ",
            y[:, 2].min(),
            "max rate",
            np.abs(y[:, 10:13]).max(),
        )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    np.savez(args.out, x=x, u=u)


if __name__ == "__main__":
    main()
