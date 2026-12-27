"""Fast-Planner's cubic B-spline cost on a complete FlightBench topological seed.

The topology is supplied offline. This module ports the trajectory objective;
it does not implement online mapping or Fast-Planner's kinodynamic front end.
"""

import time

import jax.numpy as j
import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import minimize

from . import env, maps, plant

SPACING = 0.5
VMAX = 3.0
AMAX = 6.0
INTERVAL = SPACING / VMAX


def objective(controls, gates, tree):
    """Return a differentiable objective and gradient for the free control points."""
    m = len(controls)
    first, second, third = [np.diff(np.eye(m), n, axis=0) for n in (1, 2, 3)]
    collocation = (controls[:-2] + 4 * controls[1:-1] + controls[2:]) / 6
    idx = np.linalg.norm(collocation[:, None] - gates[None], axis=-1).argmin(axis=0)
    gate = np.zeros((len(gates), m))
    for i, k in enumerate(idx):
        gate[i, k : k + 3] = np.array([1.0, 4.0, 1.0]) / 6

    def score(x):
        q = controls.copy()
        q[3:-3] = x.reshape(-1, 3)
        jerk = third @ q
        error = gate @ q - gates
        value = 10.0 * (jerk**2).sum() + 100.0 * (error**2).sum()
        grad = 20.0 * third.T @ jerk + 200.0 * gate.T @ error
        # Inflating the obstacle by 9 cm shifts the 40 cm soft clearance threshold.
        d, near = tree.query(q[3:-3])
        penetration = np.minimum(d - 0.09 - 0.40, 0.0)
        value += 5.0 * (penetration**2).sum()
        grad[3:-3] += (
            10.0 * (penetration / np.maximum(d, 1e-8))[:, None] * (q[3:-3] - tree.data[near])
        )
        for matrix, bound in [(first / INTERVAL, VMAX), (second / INTERVAL**2, AMAX)]:
            v = matrix @ q
            violation = np.maximum(v**2 - bound**2, 0.0)
            value += 1e-5 * (violation**2).sum()
            grad += 4e-5 * matrix.T @ (violation * v)
        return value, grad[3:-3].ravel()

    return score


def plan(raw, gates, tree):
    points, _ = maps.resample(raw, SPACING)
    control = np.vstack([raw[0], raw[0], points, raw[-1], raw[-1], raw[-1]])
    score = objective(control, gates, tree)
    x0 = control[3:-3].ravel()
    result = minimize(
        score, x0, jac=True, method="L-BFGS-B", options={"maxiter": 500, "ftol": 1e-10}
    )
    initial = score(x0)[0]
    control[3:-3] = result.x.reshape(-1, 3)
    # Uniformly lengthen the timeline if a sampled derivative violates its limit.
    knots = (np.arange(len(control) + 4) - 3) * INTERVAL
    curve = BSpline(knots, control, 3)
    end = knots[-4]
    grid = np.linspace(0.0, end, 4096)
    vmax = np.linalg.norm(curve(grid, 1), axis=1).max()
    amax = np.linalg.norm(curve(grid, 2), axis=1).max()
    factor = max(1.0, vmax / VMAX, np.sqrt(amax / AMAX))
    t = np.minimum(np.arange(env.LIMIT) * plant.DT / factor, end)
    target = np.column_stack([curve(t), curve(t, 1) / factor, curve(t, 2) / factor**2])
    stats = dict(
        start_cost=float(initial),
        cost=float(result.fun),
        iterations=int(result.nit),
        duration=float(end * factor),
        max_speed=float(vmax / factor),
        max_acceleration=float(amax / factor**2),
        reference_gap=float(tree.query(curve(grid))[0].min()),
    )
    return target.astype(np.float32), stats


def prepare(path, checker):
    targets = []
    info = {}
    with np.load(path, allow_pickle=False) as data:
        for i, name in enumerate(maps.NAMES):
            raw = data[f"polyline{i}"]
            gates = data["gates"][i, : data["n_gates"][i]]
            tree = checker.trees[maps.MAP_ID[i]]
            start = time.perf_counter()
            target, meta = plan(raw, gates, tree)
            meta["fit_ms"] = (time.perf_counter() - start) * 1000
            targets.append(target)
            info[name] = meta
    return j.asarray(np.stack(targets)), info


def command(bank, model, f):
    target = bank["spline"][f.scene, j.minimum(f.age, env.LIMIT - 1)]
    look = bank["spline"][f.scene, j.minimum(f.age + 3, env.LIMIT - 1)]
    p, v, feed = j.split(target, 3, axis=1)
    a = (p - f.body.pos) * j.array([8.0, 8.0, 12.0]) + (v - f.body.vel) * j.array([3.3, 3.3, 4.7])
    a += feed + f.body.vel * j.array([0.5, 0.5, 0.57])
    yaw = j.arctan2(look[:, 4], look[:, 3])
    return env.acceleration_to_cmd(model, a, yaw)
