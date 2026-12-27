"""Finite differences across held contact intervals and a test for changes of branch."""

import jax
import jax.numpy as j
import numpy as np

from .. import plant, train
from . import agents, arena
from .runner import LOW, actor_for, write


def check(n):
    """Probe all six aim coordinates with one independent direction per trajectory."""
    p = plant.load_vehicle("release/vehicle.toml", "release/controller.toml")
    low = train.load(LOW)
    key, noise, angle = jax.random.split(jax.random.key(492617), 3)
    actor = actor_for(97)
    e = 0.3 * jax.random.normal(noise, (3, n, 2))
    u = jax.random.normal(angle, e.shape)
    u = u / j.linalg.norm(u, axis=(0, 2), keepdims=True)

    def objective(eps):
        seg, events = arena.simulate(p, low, actor, key, eps, remat=True, trace=True)
        scores = agents.team_return(seg)
        return scores.sum(), (scores, events)

    (_, (scores, events)), g = jax.jit(jax.value_and_grad(objective, has_aux=True))(e)
    reverse = (g * u).sum((0, 2))
    forward = jax.jit(objective)
    report = []
    for delta in (0.032, 0.008, 0.002):
        _, (plus, ev_plus) = forward(e + delta * u)
        _, (minus, ev_minus) = forward(e - delta * u)
        finite = (plus - minus) / (2 * delta)
        # This checks discrete contacts, crossings, and terminal codes. Other branch
        # changes (motor saturation, policy clipping) can still occur within a pair.
        stable = j.all((ev_plus == events) & (ev_minus == events), axis=(0, 2))
        a, b, mask = map(np.asarray, (reverse, finite, stable))

        def errors(i):
            if not i.any():
                return None
            d = a[i] - b[i]
            norm = np.linalg.norm(a[i]) * np.linalg.norm(b[i])
            return dict(
                n=int(i.sum()),
                rms=float(np.sqrt((d * d).mean())),
                median=float(np.median(np.abs(d))),
                cosine=float(np.dot(a[i], b[i]) / max(1e-12, norm)),
            )

        report.append(dict(delta=delta, stable=errors(mask), changed=errors(~mask)))
    return dict(
        episodes=n,
        device=jax.devices()[0].device_kind,
        seed=492617,
        reward=float(scores.mean()),
        rms_reverse=float(j.sqrt(j.mean(reverse**2))),
        probes=report,
    )


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    report = check(args.episodes)
    write(args.output / "gradcheck.json", report)
    print(report)
