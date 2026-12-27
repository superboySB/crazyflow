"""Check local gradients by forward-mode AD and a range of finite perturbations."""

from argparse import ArgumentParser
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

from . import evaluate, gradients, model, plant, task, trials
from . import network as nn

STEPS = (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1)


def directions(scene, axis):
    first = jax.random.normal(axis, scene.start.shape)
    first = first / j.linalg.norm(first, axis=(-1, -2), keepdims=True)
    noise = jax.random.normal(jax.random.fold_in(axis, 1), (model.H, *scene.start.shape))
    noise = noise / j.sqrt(j.sum(noise**2, axis=(0, 2, 3), keepdims=True))
    return {"first": j.zeros_like(noise).at[0].set(first), "all": noise}


def for_forward_mode(pi, s, noise):
    """The initial Euler orientation depends only on the fixed initial state.

    Forward AD of the rotation norm at exact zero produces 0/0 on the
    first tick. Exclude only that *constant* quaternion from the tangent,
    leaving its primal value, all motor response and later updates intact.
    """

    def decision(carry, pair):
        data, prev = carry
        e, t = pair
        x = plant.flight_state(data)
        z = nn.apply(pi, task.observe(x, prev, s)) + e
        u = task.action(z, x, prev, s)

        def tick(a, k):
            b, _ = plant.tick(a, None)
            q = b.states.quat
            q = j.where((t == 0) & (k == 0), jax.lax.stop_gradient(q), q)
            return b.replace(states=b.states.replace(quat=q)), None

        dn = jax.lax.scan(
            tick, plant.state_control(data, plant.command(data, u)), j.arange(plant.TICKS)
        )[0]
        r = task.reward(x[..., :2], dn.states.pos[..., :2], u, prev, s)
        return (dn, u), r

    start = plant.initial(s.start, s.wind), j.zeros_like(s.start)
    r = jax.lax.scan(decision, start, (noise, j.arange(model.H)))[1]
    return gradients.discounted(r)


@jax.jit
def tangent(pi, s, direction):
    return jax.jvp(lambda e: for_forward_mode(pi, s, e), (j.zeros_like(direction),), (direction,))[
        1
    ]


@jax.jit
def adjoint(pi, s, e):
    return jax.grad(lambda x: gradients.physical(pi, s, x).sum())(e)


@jax.jit
def difference(pi, s, d, h):
    return (gradients.physical(pi, s, d * h) - gradients.physical(pi, s, -d * h)) / (2 * h)


def compare(ref, other):
    return dict(
        cosine=float(gradients.angle(ref[None], other[None])[0]),
        relative_error=float(np.linalg.norm(ref - other) / np.linalg.norm(ref)),
        values=other.tolist(),
    )


def run(root, out):
    report = evaluate.read(out / "gradients.json")
    key, axis = jax.random.split(jax.random.key(report["key"]))
    s = task.scene(key, report["n"], "stress")
    dirs = directions(s, axis)
    rows = []
    for entry in report["rows"]:
        name, seed = entry["actor"], entry["seed"]
        pi = nn.load(root / name / str(seed) / "best.npz")
        g = adjoint(pi, s, j.zeros_like(dirs["first"]))
        for which, d in dirs.items():
            ref = np.asarray(j.sum(g * d, axis=(0, 2, 3)))
            fwd = compare(ref, np.asarray(tangent(pi, s, d)))
            values = [compare(ref, np.asarray(difference(pi, s, d, h))) for h in STEPS]
            row = dict(
                actor=name,
                seed=seed,
                direction=which,
                reverse=ref.tolist(),
                forward=fwd,
                finite=values,
            )
            if which == "first":
                row["previous"] = compare(ref, np.asarray(entry["derivative"]))
            print(
                name,
                seed,
                which,
                "AD",
                round(fwd["cosine"], 6),
                "error",
                round(fwd["relative_error"], 6),
                "FD",
                [round(t["cosine"], 3) for t in values],
                flush=True,
            )
            rows.append(row)
    nn.report(out / "sensitivity.json", dict(steps=STEPS, rows=rows))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--release", type=Path, default=trials.ROOT)
    p.add_argument("--out", type=Path, default=trials.OUT)
    a = p.parse_args()
    run(a.release, a.out)
