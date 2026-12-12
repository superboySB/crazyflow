"""Deterministic first-episode evaluation with paired scenes and substep checks."""

import argparse
import json
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import physics as ph
from . import task
from .policy import load_policy as load_policy
from .rollout import rollout


@partial(jax.jit, static_argnames=("kind", "custom_roll", "custom_offset"))
def _replay(params, key, domain, height, tilt, start, *, kind, custom_roll, custom_offset):
    s = task.sample(
        key,
        1,
        domain=domain,
        height=height,
        roll=tilt if custom_roll else None,
        offset=start if custom_offset else None,
    )
    path = rollout(params, s, kind, record=True)
    info = task.assess(path.ticks, s)
    return dict(
        ticks=path.ticks[:, :, 0, :].reshape(-1, 17),
        state=jnp.concatenate([s.initial[None], path.following], axis=0)[:, 0],
        ref=s.ref[:, 0],
        rgb=path.rgb[:, 0],
        action=path.action[:, 0],
        roll=s.roll[0],
        half=s.half[0],
        **{k: v[0] for k, v in info.items()},
    )


def replay(policy, seed, *, roll=None, height=0.11, domain=1.0, offset=None):
    kind, params = policy
    result = _replay(
        params,
        jax.random.key(seed),
        float(domain),
        float(height),
        float(roll or 0.0),
        jnp.asarray(offset if offset is not None else [0.0, 0.0]),
        kind=kind,
        custom_roll=roll is not None,
        custom_offset=offset is not None,
    )
    return dict(dt=ph.DT, **{k: np.asarray(v) if v.ndim else v.item() for k, v in result.items()})


@partial(jax.jit, static_argnames=("kind", "batch", "blind"))
def _batch(params, key, height, domain, *, kind, batch, blind):
    s = task.sample(key, batch, domain=domain, height=height)
    trace = rollout(params, s, kind, blind=blind)
    info = task.assess(trace.ticks, s)
    x = trace.ticks.reshape(-1, batch, 17)
    idx = jnp.argmin(jnp.abs(x[..., 0]), axis=0)
    gate = x[idx, jnp.arange(batch)]
    local = (task.frame(s.roll) @ gate[..., :3, None])[..., 0]
    return dict(
        **info,
        short_mm=jnp.abs(local[:, 2]) * 1000,
        wide_mm=jnp.abs(local[:, 1]) * 1000,
        roll=s.roll,
        tilt_error_deg=jnp.rad2deg(jnp.abs(ph.angles(gate)[:, 0] - s.roll)),
        cost=trace.cost.mean(0),
        exit_x=x[-1, :, 0],
        speed=gate[:, 7],
    )


def evaluate(policy, *, seed=91371, episodes=4096, batch=512, height=0.11, domain=1.0, blind=False):
    kind, params = policy
    if min(episodes, batch, height) <= 0 or domain < 0:
        raise ValueError("Use positive episodes, batch, height and nonnegative domain.")
    if blind and kind != "rgb":
        raise ValueError("The camera ablation requires an RGB policy.")
    parts = []
    for i in range((episodes + batch - 1) // batch):
        key = jax.random.fold_in(jax.random.key(seed), i)
        parts.append(
            jax.device_get(
                _batch(
                    params, key, float(height), float(domain), kind=kind, batch=batch, blind=blind
                )
            )
        )
    data = jax.tree.map(lambda *v: np.concatenate(v)[:episodes], *parts)
    cross = np.isfinite(data["margin"])
    high = np.abs(data["roll"]) > np.deg2rad(20.0)

    def mean(k):
        return float(data[k][cross].mean()) if cross.any() else None

    result = dict(
        kind=kind,
        domain=domain,
        height=height,
        blind=blind,
        seed=seed,
        batch=batch,
        episodes=episodes,
        success=int(data["success"].sum()),
        success_rate=float(data["success"].mean()),
        steep_episodes=int(high.sum()),
        steep_success=int(data["success"][high].sum()),
        collision=int(data["collision"].sum()),
        reached=int(cross.sum()),
        ground=int(data["grounded"].sum()),
        nonfinite=int((~data["valid"]).sum()),
        margin_p05_mm=float(1000 * np.percentile(data["margin"][cross], 5))
        if cross.any()
        else None,
        short_mae_mm=mean("short_mm"),
        wide_mae_mm=mean("wide_mm"),
        tilt_mae_deg=mean("tilt_error_deg"),
        vx_mps=mean("speed"),
    )
    return result, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--seed", type=int, default=91371)
    parser.add_argument("--episodes", type=int, default=4096)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--domain", type=float, default=1.0)
    parser.add_argument("--height", type=float, default=0.11)
    parser.add_argument("--blind", action="store_true")
    parser.add_argument("--output")
    args = vars(parser.parse_args())
    policy = load_policy(args.pop("checkpoint"))
    out = args.pop("output")
    result, data = evaluate(policy, **args)
    print(json.dumps(result, indent=2))
    if out:
        dst = Path(out)
        dst.mkdir(parents=True, exist_ok=False)
        (dst / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
        np.savez_compressed(dst / "episodes.npz", **data)


if __name__ == "__main__":
    main()
