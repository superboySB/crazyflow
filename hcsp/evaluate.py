"""Held-out tournament, scripted drills and matched controller-only ablation."""

import json

import jax
import jax.numpy as j
import numpy as np

from . import game, league, plant, train


def tactics(name, key, n, mixture):
    if name == "duel":
        return jax.random.choice(jax.random.fold_in(key, 198), 6, (n, 2), p=j.asarray(mixture))
    # Both first passers wait in the middle in controlled drills.
    return 1 + 3 * jax.random.randint(jax.random.fold_in(key, 91), (n, 2), 0, 2)


def stats(events, server):
    """Return counts, and per-match metadata for deterministic replay selection."""
    end, result = map(np.asarray, league.terminal(j.asarray(events)))
    first = np.arange(len(events))[:, None]
    valid = (first <= end) & (events[..., 5] == 0)
    hitters = np.where(valid, events[..., 0], -1)
    hits = (hitters >= 0).sum(axis=0)
    crosses = (events[..., 1] == 1) & valid
    # Require ordered touches across both sides. The first contact is the serve.
    ordinal = np.maximum((hitters >= 0).cumsum(0) - 1, 0)
    expected = 3 * (server ^ (((ordinal + 2) // 3) % 2).astype(bool)) + np.where(
        ordinal > 0, (ordinal - 1) % 3, 0
    )
    mismatches = (hitters != expected) & (hitters >= 0)

    def crossed_after(k):
        order = (hitters >= 0).cumsum(axis=0)
        return (crosses & (order == k)).any(0) & ~(mismatches & (ordinal < k)).any(0)

    serve = crossed_after(1)
    attack = serve & crossed_after(4)
    both = attack & crossed_after(7)
    code = events[end, np.arange(len(end)), 5]
    report = dict(
        episodes=len(end),
        serve_crossed=int(serve.sum()),
        return_crossed=int(attack.sum()),
        both_crossed=int(both.sum()),
        mean_hits=float(hits.mean()),
        mean_seconds=float((end + 1).mean() * plant.DT),
        near_wins=int((result == 1).sum()),
        far_wins=int((result == -1).sum()),
        near_serves=int((~server).sum()),
        draws=int((result == 0).sum()),
        termination=dict(
            zip(
                ["timeout", "hit_fault", "net", "landing", "drone"],
                np.bincount(code, minlength=5).tolist(),
            )
        ),
        hit_histogram={str(k): int((hits == k).sum()) for k in np.unique(hits)},
    )
    return report, (end, hits, result, both)


def evaluate(args):
    run = args.run
    p = plant.load_vehicle(run / "vehicle.toml", run / "controller.toml")
    params = train.load(run / "best.npz")
    strategy = json.loads((run / "strategy.json").read_text())
    if league.fingerprint(run / "best.npz") != strategy["sha256"]:
        raise ValueError("Recompute strategy for this checkpoint using ./dani solve")
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    n = args.episodes
    key = jax.random.key(args.seed)

    @jax.jit
    def simulate(params, case, tactics):
        state, frames = game.play(p, params, key, n, case, tactics)
        return state.side, frames

    report = {
        "checkpoint": strategy["sha256"],
        "seed": args.seed,
        "episodes": n,
        "backend": jax.default_backend(),
        "cases": {},
        "no_residual": {},
    }
    for name, case in game.CASES.items():
        team = tactics(name, key, n, strategy["mixture"])
        for mode in ("cases", "no_residual"):
            weights = params if mode == "cases" else jax.tree.map(j.zeros_like, params)
            server, (x, b, v, events) = jax.device_get(simulate(weights, case, team))
            metrics, (end, hits, result, both) = stats(events, server)
            print(mode, name, metrics, flush=True)
            report[mode][name] = metrics
            if mode == "no_residual":
                continue
            # First ordered two-way return for drills; first resolved point for competitive play.
            candidates = both if name != "duel" else ((result != 0) & (hits >= 4))
            episode = int(np.argmax(candidates)) if candidates.any() else int(np.argmax(hits))
            stop = int(end[episode]) + 1
            metrics["clip"] = dict(
                episode=episode,
                ticks=stop,
                hits=int(hits[episode]),
                result=int(result[episode]),
                tactics=np.asarray(team[episode]).tolist(),
            )
            np.savez_compressed(
                out / f"{name}.npz",
                x=x[:stop, episode],
                ball=b[:stop, episode],
                velocity=v[:stop, episode],
                events=events[:stop, episode],
            )
        (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
