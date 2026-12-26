"""Independent, full-length SingleJuggle evaluation with all starts in the denominator."""

from pathlib import Path

import jax
import numpy as np

from .physics import DT, LIGHT, ORIGINAL, setup
from .task import SUITES, Record, reset, rollout
from .train import load, write_json


def report(r):
    full = ~r.terminated.any(axis=0)
    hits = r.true_hit.sum(axis=0)
    unbacked = r.true_hit & (r.contacts == 0)
    success = full & (hits >= 10) & ~unbacked.any(axis=0)
    first = r.contacts.cumsum(axis=0) > 0
    # Exclude the first fall, which can earn an upstream apex reward at t=20 ms.
    high = (r.high & first).sum(axis=0)
    z = r.pose[:, :, 2]
    good = ((z > 0.85) & (z < 1.15) & r.true_hit).sum(axis=0)
    if not np.isfinite(r.pose).all() or not np.isfinite(r.reward).all():
        raise ValueError("Non-finite evaluation record")
    return {
        "episodes": len(full),
        "success": int(success.sum()),
        "full_10s": int(full.sum()),
        "mean_seconds": float(r.alive.sum(axis=0).mean() * DT),
        "mean_impulses": float(r.contacts.sum(axis=0).mean()),
        "mean_hits": float(r.hit.sum(axis=0).mean()),
        "mean_true_hits": float(hits.mean()),
        "true_hit_histogram": np.bincount(hits).tolist(),
        "mean_height_qualified_hits": float(good.mean()),
        "mean_post_contact_highs": float(high.mean()),
        "wrong_hit_episodes": int(r.wrong.any(axis=0).sum()),
        "true_hits_without_impulse": int(unbacked.sum()),
        "mean_return": float(r.reward.sum(axis=0).mean()),
    }


def save_trace(path, suite, seed, initial, restitution, wind, plant, mass, r, index):
    start = np.concatenate([initial.pos[index], initial.quat[index], initial.ball[index]])
    keep = int(r.alive[:, index].sum())
    one = {name: getattr(r, name)[:keep, index] for name in Record._fields}
    np.savez_compressed(
        path,
        **one,
        initial=start,
        episode=index,
        seed=seed,
        suite=suite,
        restitution=float(restitution[index, 0]),
        wind=wind[index],
        mass=mass,
        vehicle_mass=float(np.broadcast_to(plant["mass"], (len(wind), 1))[index, 0]),
    )


def evaluate(args):
    if args.sweep and args.suite not in ("all", "nominal"):
        raise ValueError("--sweep requires --suite nominal or all")
    if not 0 <= args.episode < args.episodes:
        raise ValueError("--episode must fall within the evaluated batch")
    weights, model, step = load(args.weights)
    p, c = setup(model)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    result = {"step": step, "seed": args.seed, "suites": {}}
    key = jax.random.key(args.seed)
    n = args.episodes
    suites = SUITES if args.suite == "all" else [args.suite]
    for suite in suites:
        mass = ORIGINAL if suite == "original" else LIGHT
        w, plant, wind, restitution = reset(key, n, p, suite)
        run = jax.jit(lambda net, kg: rollout(net, key, n, p, c, suite, ball_mass=kg))
        records = jax.device_get(run(weights, mass))
        scores = report(records)
        scores["ball_g"] = round(1000 * mass, 3)
        print(suite, scores, flush=True)
        result["suites"][suite] = scores
        save_trace(
            out / f"{suite}.npz",
            suite,
            args.seed,
            w,
            restitution,
            wind,
            plant,
            mass,
            records,
            args.episode,
        )
        if args.sweep and suite == "nominal":
            result["sweep"] = {}
            for grams in (1.0, 2.7, 4.72, 5.0, 7.0, 10.0, 15.0, 47.2):
                metrics = report(jax.device_get(run(weights, grams / 1000)))
                result["sweep"][str(grams)] = metrics
                print(f"{grams:g} g: {metrics['success']}/{n}", flush=True)
    write_json(out / "scores.json", result)
