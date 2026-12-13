"""Read out narrow-view memories on the same wide-view expert flights, with held-out probes."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from experiments.gap.run import SOURCE, predict, scene
from zuanfeng import bundle, physics, policy, task, vision

from .study import observe


@jax.jit
def teacher_flight(actor: dict, key: jax.Array) -> tuple:
    """Generate supervised targets on identical wide-view trajectories for all encoders."""
    s = scene(key, 128, False)

    def step(carry: tuple, i: jax.Array) -> tuple:
        state, previous, h = carry
        rgb = vision.render(state[:, :3], physics.rotation(state), s.roll, s.half, s.sensor_keys[i])
        q, wide, mask = observe(rgb)
        rp = physics.angles(state)
        inp = policy._inputs(q, rp, previous)
        u, h = policy.visual_step(actor, wide, rp, previous, h)
        y, _ = physics.step(state, previous, u, s.disturbances[i])
        narrow = (task.frame(s.roll) @ state[:, :3, None])[:, 2, 0] * 1000
        return (y, u, h), (inp, h, u, mask, narrow)

    init = s.initial, jnp.broadcast_to(physics.NEUTRAL, (128, 4)), policy.empty_history(actor, 128)
    return jax.lax.scan(step, init, jnp.arange(18))[1]


@jax.jit
def readout(actor: dict, head: tuple, inp: jax.Array, u: jax.Array) -> tuple:
    """Use causal RGB, IMU and prior commands for the actor, never wide-view labels."""

    def step(h: jax.Array, obs: jax.Array) -> tuple:
        action, h = policy._act(actor, obs, h)
        return h, (h, action)

    _, (memory, action) = jax.lax.scan(step, policy.empty_history(actor, inp.shape[1]), inp)
    forecast = predict(head, memory[:-1], u[:-1])
    return memory, action, forecast


def measures(actor: dict, head: tuple, rows: tuple) -> dict:
    """Fit an identical ridge on the first half, then score only the second half."""
    obs, teacher_h, u, cut, label = rows
    h, action, forecast = jax.device_get(readout(actor, head, obs, u))
    t = np.arange(18)[:, None]
    subset = cut & (t >= 1) & (t <= 16)
    split = len(cut[0]) // 2
    train = subset & (np.arange(len(cut[0]))[None, :] < split)
    test = subset & ~train
    a, b = h[train].astype(float), h[test].astype(float)
    c, d = label[train].astype(float), label[test].astype(float)
    center = a.mean(0)
    x = a - center
    w = np.linalg.solve(x.T @ x + 0.01 * np.eye(x.shape[-1]), x.T @ (c - c.mean()))
    rmse = np.mean(((b - center) @ w + c.mean() - d) ** 2) ** 0.5
    normalized = (action - u) / np.asarray(policy.ACRO_SCALE)
    return dict(
        n_fit=int(train.sum()),
        n_test=int(test.sum()),
        short_axis_rmse_mm=float(rmse),
        memory_mse=float(np.mean((h[test] - teacher_h[test]) ** 2)),
        action_mse=float(np.mean(normalized[test] ** 2)),
        future_mse=float(np.mean((forecast - teacher_h[1:])[test[:-1]] ** 2)),
        persistence_mse=float(np.mean((h[:-1] - teacher_h[1:])[test[:-1]] ** 2)),
    )


def main() -> None:
    """Compute fixed-distribution representation metrics from the saved models."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--seed", type=int, default=1839000)
    a = p.parse_args()
    cfg = json.loads((a.folder / "settings.json").read_text())
    teacher = jax.tree.map(jnp.asarray, bundle.extract(SOURCE, 3))
    samples = [teacher_flight(teacher, jax.random.key(a.seed + i)) for i in range(8)]
    data = tuple(np.concatenate(items, 1) for items in zip(*samples, strict=True))
    report = {"seed": a.seed, "policies": {}}
    for seed in cfg["seeds"]:
        for arm in cfg["arms"]:
            tag = f"{seed}-{arm}"
            actor = policy.load_policy(a.folder / f"{tag}.npz")
            with np.load(a.folder / f"{tag}-head.npz") as f:
                head = tuple(jnp.asarray(f[f"w{i}"]) for i in range(4))
            if "initial" not in report["policies"]:
                initial = measures(teacher, head, data)
                initial.pop("future_mse")
                report["policies"]["initial"] = initial
            report["policies"][tag] = measures(actor, head, data)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
