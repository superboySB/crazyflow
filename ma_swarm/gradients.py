"""Compare action derivatives without changing the actor, disturbances, or starting state."""

import argparse
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

from . import arena, evaluate, mimic, model, task, trials
from . import network as nn

KEY = 322789
EPSILON = 0.003


def discounted(r):
    return j.sum(r * task.GAMMA ** j.arange(r.shape[0])[:, None], axis=0)


def physical(pi, s, noise):
    return discounted(arena.physical_rewards(pi, s, noise, True))


def probe(pi, s, direction):
    """The derivative of a sum equals the per-scene derivative for disjoint inputs."""
    e = j.zeros((model.H, *s.start.shape))
    g = jax.grad(lambda x: physical(pi, s, x).sum())(e)
    positive = physical(pi, s, e.at[0].set(EPSILON * direction))
    negative = physical(pi, s, e.at[0].set(-EPSILON * direction))
    analytic = j.sum(g[0] * direction, (-1, -2))
    return g, analytic, (positive - negative) / (2 * EPSILON)


def stationary(pi, wm, critic, s):
    """All three methods use exactly the same forward trajectory and actor."""
    e = j.zeros((model.H, *s.start.shape))

    def grad(c, w):
        return jax.grad(lambda x: -mimic.chunks(pi, wm, c, s, x, w)[0])(e) * len(s.start) * model.H

    return grad(None, model.H), grad(critic, arena.WINDOW), grad(None, arena.WINDOW)


def online(pi, wm, critic, s):
    """Start at t=0, compare the first window with and without its end value."""
    e = j.zeros((arena.WINDOW, *s.start.shape))
    path = mimic.Path(j.pad(s.start, ((0, 0), (0, 0), (0, 10)))[None], e, None, None)
    starts = j.zeros((len(s.start),), dtype=j.int32)

    def objective(noise):
        loss, (_, _, v) = mimic.imagine(pi, wm, critic, s, path, starts, noise, arena.WINDOW)
        total = -loss * len(s.start) * arena.WINDOW
        return j.stack((total, total - task.GAMMA**arena.WINDOW * v.sum()))

    return jax.jacrev(objective)(e)


def angle(a, b):
    x, y = [np.asarray(v, dtype=np.float64).reshape(len(v), -1) for v in [a, b]]
    norms = np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1)
    if np.min(norms) < 1e-12 or not np.isfinite(norms).all():
        raise ValueError("undefined gradient angle")
    return (x * y).sum(-1) / norms


def values(g, true):
    # Entire action sequences for each of n independent worlds.
    ref = np.swapaxes(true[: len(g)], 0, 1)
    measured = np.swapaxes(g, 0, 1)
    cos = angle(measured, ref)

    def norm(a):
        return np.linalg.norm(a.reshape(len(a), -1), axis=-1)

    return dict(
        mean=float(np.mean(cos)),
        median=float(np.median(cos)),
        opposite=int((cos < 0).sum()),
        norm_ratio=float(np.median(norm(measured) / norm(ref))),
        cosines=cos.tolist(),
    )


def run(root, out, n=64):
    seeds = evaluate.read(root / "sm_frozen" / "config.json")["seeds"]
    key, axis = jax.random.split(jax.random.key(KEY))
    scene = task.scene(key, n, "stress")
    direction = jax.random.normal(axis, scene.start.shape)
    direction = direction / j.linalg.norm(direction, axis=(-1, -2), keepdims=True)
    rows = []
    forward = jax.jit(probe)
    frozen = jax.jit(stationary)
    first_window = jax.jit(online)
    for method in ("sm_frozen", "supermimic"):
        for seed in seeds:
            base = root / method / str(seed)
            pi, critic = [nn.load(base / f"{name}.npz") for name in ("best", "critic")]
            ref, ad, fd = jax.device_get(forward(pi, scene, direction))
            fd_cos = float(angle(ad[None], fd[None])[0])
            diff = float(np.linalg.norm(ad - fd) / np.linalg.norm(ad))
            if method == "sm_frozen":
                wm = nn.load(root / "models" / str(seed) / "best.npz")
                grads = jax.device_get(frozen(pi, wm, critic, scene))
                labels = ("full", "terminal", "cut")
            else:
                wm = nn.load(base / "model.npz")
                grads = jax.device_get(first_window(pi, wm, critic, scene))
                labels = ("terminal", "cut")
            summary = {label: values(g, ref) for label, g in zip(labels, grads, strict=True)}
            print(
                method,
                seed,
                "finite difference",
                round(fd_cos, 5),
                {k: round(v["mean"], 5) for k, v in summary.items()},
                flush=True,
            )
            rows.append(
                dict(
                    actor=method,
                    seed=seed,
                    finite_cos=fd_cos,
                    relative_error=diff,
                    derivative=ad.tolist(),
                    finite_difference=fd.tolist(),
                    comparison=summary,
                )
            )
    out.mkdir(exist_ok=True, parents=True)
    nn.report(
        out / "gradients.json",
        dict(n=n, backend=jax.default_backend(), key=KEY, epsilon=EPSILON, rows=rows),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=trials.ROOT)
    parser.add_argument("--out", type=Path, default=trials.OUT)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.release, args.out, 8 if args.smoke else 64)
