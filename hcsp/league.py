"""Estimate a zero-sum match table from closed-loop play; solve its symmetric meta-game."""

import hashlib
import json

import jax
import jax.numpy as j
import numpy as np
from scipy.optimize import linprog

from . import game, plant, train

TACTICS = ["left/left", "left/center", "left/right", "right/left", "right/center", "right/right"]


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def terminal(events):
    """Each parallel match contributes exactly its first terminal frame or its timeout."""
    first = (events[..., 5] != 0).argmax(axis=0)
    done = (events[..., 5] != 0).any(axis=0)
    end = j.where(done, first, events.shape[0] - 1)
    final = events[end, j.arange(events.shape[1])]
    return end, final[:, 2] - final[:, 3]


def equilibrium(payoff):
    """Maximize worst-case row payoff. Augment the strategy vector with game value."""
    n = len(payoff)
    lp = linprog(
        c=np.r_[np.zeros(n), -1.0],
        A_ub=np.c_[-payoff.T, np.ones(n)],
        b_ub=np.zeros(n),
        A_eq=[np.r_[np.ones(n), 0.0]],
        b_eq=[1.0],
        bounds=[(0.0, 1.0)] * n + [(None, None)],
        method="highs",
    )
    if not lp.success:
        raise RuntimeError(lp.message)
    weights = np.maximum(lp.x[:-1], 0.0)
    return weights / weights.sum()


def solve(args):
    run = args.run
    p = plant.load_vehicle(run / "vehicle.toml", run / "controller.toml")
    params = train.load(run / "best.npz")
    n = args.pairs
    pairs = j.array([(i, k) for i in range(6) for k in range(6)])

    @jax.jit
    def scores(key):
        def payoff(pair):
            _, frames = game.play(p, params, key, n, game.CASES["duel"], j.tile(pair, (n, 1)))
            return terminal(frames[-1])[1]

        return jax.vmap(payoff)(pairs).reshape(6, 6, n)

    results = np.asarray(scores(jax.random.key(args.seed)))
    table = results.mean(axis=2)
    # Pool the two colors to remove a server/side sample imbalance.
    symmetric = 0.5 * (table - table.T)
    mixture = equilibrium(symmetric)
    report = {
        "sha256": fingerprint(run / "best.npz"),
        "seed": args.seed,
        "pairs": n,
        "order": TACTICS,
        "near_wins": (results > 0).sum(-1).tolist(),
        "far_wins": (results < 0).sum(-1).tolist(),
        "payoff": symmetric.tolist(),
        "mixture": mixture.tolist(),
        "worst_case": float((mixture @ symmetric).min()),
    }
    path = run / "strategy.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(path, "mixture", mixture)
    print("Empirical payoff (near minus far, pooled sides)\n", symmetric)
