"""Audit the local predictions of learned and physical transitions on the same policy."""

import json

import jax
import jax.numpy as jnp
import numpy as np

from pursuit import learning

from . import common as c
from . import online, real, world
from .extended import N, scenes
from .paired import digest


def agreement(truth, prediction):
    """Cosine for the nine-dimensional joint decision, with a finite norm guard."""
    a, b = (np.asarray(x, dtype=np.float64).reshape(len(x), -1) for x in (truth, prediction))
    dot = np.sum(a * b, -1)
    normalizer = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    valid = normalizer > 1e-12
    if not valid.any() or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise FloatingPointError("Empty or non-finite derivative audit")
    cos = dot[valid] / normalizer[valid]
    return dict(
        mean=float(cos.mean()),
        median=float(np.median(cos)),
        aligned=float(np.mean(cos > 0)),
        valid=int(valid.sum()),
    )


def first_gradient(low, tables, h):
    """d(sum of window rewards + V_terminal)/d(first latent action) by scene."""

    @jax.jit
    def evaluate(net, value, model, scene, initial, index):
        zeros = jnp.zeros_like(scene.agents)

        def objective(first):
            eps = jnp.zeros((h, *first.shape)).at[0].set(first)
            reward, bootstrap = online.window(
                net, value, model, low, tables, scene, initial, index, eps
            )
            return (reward.sum(0) + bootstrap).sum(), reward

        (_, reward), gradient = jax.value_and_grad(objective, has_aux=True)(zeros)
        return gradient, reward

    return evaluate


def diagnose(args, cfg):
    low, meta = learning.read(world.LOW)
    tables = meta["tables"]
    scene = scenes("stress")
    noise = jnp.zeros((c.H, N, 3, 3))
    h = cfg["online"]["horizon"]
    starts = jax.random.randint(jax.random.key(936252), (N,), 0, c.H - h + 1)
    fixed = c.read(args.world / "best.npz")

    @jax.jit
    def collect(net):
        episodes = real.episode(low, tables, net, scene, noise, "online")
        initial, _, labels = online.select(episodes, starts, noise, h)
        data = tuple(x.reshape(c.H, -1, x.shape[-1]) for x in episodes.model_data)
        return initial, labels, (*data, real.domain(scene).reshape(-1, 6))

    checks = {str(x): first_gradient(low, tables, x) for x in (1, h)}
    drift = jax.jit(world.diagnostics)
    result = {}
    gradients = []
    for seed in cfg["seeds"]:
        folder = args.root / "supermimic" / str(seed)
        net = c.read(folder / "best.npz")
        value = c.read(folder / "critic.npz")
        fit = c.read(folder / "online.npz")
        initial, labels, data = collect(net)
        models = {"frozen": fixed, "online": fit}
        metrics = {
            "sha256": {n: digest(folder / f"{n}.npz") for n in ("best", "critic", "online")},
            "fixed": digest(args.world / "best.npz"),
        }
        for name, m in models.items():
            metrics[name] = {k: float(x) for k, x in drift(m, data).items()}
        per_horizon = []
        for step, check in checks.items():
            g, r = jax.device_get(check(net, value, None, scene, initial, starts))
            record = {
                "replay_reward_mae": float(np.abs(r - np.asarray(labels[: int(step)])).mean())
            }
            per_model = [g]
            for name, m in models.items():
                sim_grad, sim_reward = jax.device_get(check(net, value, m, scene, initial, starts))
                record[name] = dict(
                    agreement(g, sim_grad), reward_mae=float(np.abs(sim_reward - r).mean())
                )
                per_model.append(sim_grad)
            metrics[step] = record
            per_horizon.append(np.stack(per_model))
            print(seed, step, record, flush=True)
        gradients.append(np.stack(per_horizon))
        result[str(seed)] = metrics
    np.savez_compressed(
        args.output / "gradients.npz",
        values=np.stack(gradients),
        methods=np.array(["direct", "frozen", "online"]),
        starts=np.asarray(starts),
        horizons=np.asarray([1, h]),
        seeds=np.asarray(cfg["seeds"]),
    )
    (args.output / "diagnostics.json").write_text(json.dumps(result, indent=2) + "\n")
