"""Closed-loop tests of the RGB policy on unseen flights using native body geometry."""

import argparse
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import physics as ph
from . import policy as net
from . import task
from .camera import fly
from .deploy import RGBPolicy
from .rollout import rollout

load_policy = net.load_policy


def replay(
    policy: net.Params,
    seed: int,
    *,
    roll: float | None = None,
    min_roll: float = 0.0,
    max_roll: float = 30.0,
    height: float = task.HEIGHT,
    domain: float = 1.0,
    offset: tuple[float, float] | list[float] | np.ndarray | None = None,
) -> dict[str, np.ndarray | float | int | bool | str]:
    """Record one MuJoCo camera flight with optional gate roll and lateral start offsets.

    The roll_pitch array holds the exact two input angles for each recorded frame.
    """
    s = task.sample(
        jax.random.key(seed),
        1,
        domain=domain,
        height=height,
        roll=roll,
        offset=offset,
        min_roll=min_roll,
        max_roll=max_roll,
    )
    path = fly(policy, s, record=True)
    marks = task.assess(path["ticks"], s)
    return dict(
        control=net.control_name(policy),
        dt=ph.DT,
        ticks=np.asarray(path["ticks"]).reshape(-1, 17),
        state=path["state"][:, 0],
        action=path["action"][:, 0],
        rgb=path["rgb"][:, 0],
        roll_pitch=path["roll_pitch"][:, 0],
        ref=np.asarray(s.ref[:, 0]),
        roll=float(s.roll[0]),
        half=np.asarray(s.half[0]),
        **{k: np.asarray(v[0]).item() for k, v in marks.items()},
    )


@jax.jit
def metrics(ticks: jax.Array, s: task.Scene) -> dict[str, jax.Array]:
    """Assess all physics ticks and measure position, tilt and speed nearest the gate plane."""
    info = task.assess(ticks, s)
    x = ticks.reshape((-1, len(s.initial), 17))
    gate = x[jnp.argmin(jnp.abs(x[..., 0]), axis=0), jnp.arange(x.shape[1])]
    basis = task.frame(s.roll)
    local = (basis @ gate[..., :3, None])[..., 0]
    # Diagnose the unchanged task.assess result over the actual overlap ticks.
    # Offset and attitude can each fit individually but exceed the budget together.
    overlap, _ = task.geometry(x, s.roll, s.half)
    projected = jnp.abs(basis @ ph.rotation(x)) @ task.BOX
    shift = jnp.abs((basis @ x[..., :3, None])[..., 1:, 0])
    hit = (overlap[..., None] & (s.half - shift - projected[..., 1:] <= 0)).any(0)
    return dict(
        **info,
        roll=s.roll,
        short_mm=jnp.abs(local[:, 2]) * 1000,
        tilt_error=jnp.rad2deg(jnp.abs(ph.angles(gate)[:, 0] - s.roll)),
        speed=gate[:, 7],
        wide_hit=hit[:, 0],
        narrow_hit=hit[:, 1],
        narrow_tilt_exceeds=(overlap & (projected[..., 2] >= s.half[:, 1])).any(0),
        narrow_offset_exceeds=(overlap & (shift[..., 1] >= s.half[:, 1] - task.BOX[2])).any(0),
    )


def evaluate(
    policy: net.Params | list[RGBPolicy],
    *,
    camera: str,
    seed: int,
    episodes: int,
    batch: int,
    height: float,
    domain: float,
    blind: bool = False,
    clamp_30: bool = False,
    base_limit: bool = False,
    heading_jitter: float = 0.0,
    min_roll: float = 0.0,
    max_roll: float = 30.0,
) -> tuple[dict[str, str | int | float | bool | None], dict[str, np.ndarray]]:
    """Return aggregate and per-flight metrics for a seeded batch of closed-loop trials.

    Choose the native MuJoCo camera with `mujoco` or the analytic renderer with `jax`.
    Keep the seed and batch size fixed when comparing policies on the same scenes.
    Optional heading jitter is the half-range in degrees of the initial yaw error.
    """
    if isinstance(policy, list) and camera != "mujoco":
        raise ValueError("the standalone NumPy policy needs full-resolution MuJoCo RGB")
    if (clamp_30 or base_limit) and camera != "mujoco":
        raise ValueError("The command clamp ablation requires the native MuJoCo camera")

    @jax.jit
    def analytic(p: net.Params, s: task.Scene) -> jax.Array:
        return rollout(p, s, blind=blind).ticks

    parts = []
    for i in range((episodes + batch - 1) // batch):
        s = task.sample(
            jax.random.fold_in(jax.random.key(seed), i),
            batch,
            height=height,
            domain=domain,
            heading_jitter=np.deg2rad(heading_jitter),
            min_roll=min_roll,
            max_roll=max_roll,
        )
        if camera == "mujoco":
            ticks = fly(policy, s, blind=blind, clamp_30=clamp_30, base_limit=base_limit)["ticks"]
        else:
            ticks = analytic(policy, s)
        parts.append(jax.device_get(metrics(ticks, s)))
    data = jax.tree.map(lambda *v: np.concatenate(v)[:episodes], *parts)
    high = np.abs(data["roll"]) > np.deg2rad(20.0)
    cross = np.isfinite(data["margin"])
    control = policy[0].control if isinstance(policy, list) else net.control_name(policy)
    result = dict(
        camera=camera,
        actor="numpy" if isinstance(policy, list) else "jax",
        height=height,
        domain=domain,
        heading_jitter_deg=heading_jitter,
        min_roll_deg=min_roll,
        max_roll_deg=max_roll,
        control=control,
        blind=blind,
        seed=seed,
        episodes=episodes,
        batch=batch,
        success=int(data["success"].sum()),
        rate=float(data["success"].mean()),
        steep_episodes=int(high.sum()),
        steep_success=int(data["success"][high].sum()),
        collision=int(data["collision"].sum()),
        passed=int(data["passed"].sum()),
        grounded=int(data["grounded"].sum()),
        nonfinite=int((~data["valid"]).sum()),
        median_margin_mm=float(np.median(data["margin"][cross]) * 1000) if cross.any() else None,
        short_mae_mm=float(data["short_mm"][cross].mean()) if cross.any() else None,
        tilt_mae_deg=float(data["tilt_error"][cross].mean()) if cross.any() else None,
        vx_mps=float(data["speed"][cross].mean()) if cross.any() else None,
    )
    if clamp_30:
        result["attitude_cap_deg"] = 30
    if base_limit:
        if control == "rate10":
            result["rate_cap_rad_s"] = 6
        else:
            result["attitude_cap_deg"] = 50
    return result, data


def main() -> None:
    """Evaluate a checkpoint and optionally save summary JSON and per-episode arrays."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("assets/policy.npz"))
    parser.add_argument("--camera", choices=["mujoco", "jax"], default="mujoco")
    parser.add_argument("--actor", choices=["jax", "numpy"], default="jax")
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=574031)
    parser.add_argument("--height", type=float, default=task.HEIGHT)
    parser.add_argument("--domain", type=float, default=1.0)
    parser.add_argument(
        "--heading-jitter",
        type=float,
        default=0.0,
        help="Uniform initial heading error in ±degrees. Does not change the policy inputs.",
    )
    parser.add_argument(
        "--min-roll", type=float, default=0.0, help="Minimum absolute gate roll, degrees"
    )
    parser.add_argument(
        "--max-roll", type=float, default=30.0, help="Maximum absolute gate roll, degrees"
    )
    parser.add_argument("--blind", action="store_true")
    ablation = parser.add_mutually_exclusive_group()
    ablation.add_argument(
        "--clamp-30",
        action="store_true",
        help="Clamp a frozen attitude50 actor to ±30 degrees (MuJoCo and JAX actor only)",
    )
    ablation.add_argument(
        "--base-limit",
        action="store_true",
        help="Clamp a frozen rate10 or attitude80 actor to ±6 rad/s or ±50 degrees (MuJoCo only)",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.episodes, args.batch, args.height) <= 0 or args.domain < 0:
        parser.error("expected positive episodes, batch and height, and nonnegative domain")
    if not 0 <= args.min_roll <= args.max_roll <= 90:
        parser.error("require 0 <= min-roll <= max-roll <= 90 degrees")
    if not 0 <= args.heading_jitter <= 180:
        parser.error("--heading-jitter must lie in [0, 180] degrees")
    checkpoint = args.checkpoint
    out = args.output
    if args.actor == "numpy" and args.camera != "mujoco":
        parser.error("--actor numpy requires --camera mujoco")
    policy = (
        [RGBPolicy(checkpoint) for _ in range(args.batch)]
        if args.actor == "numpy"
        else load_policy(checkpoint)
    )
    del args.checkpoint, args.output, args.actor
    row, raw = evaluate(policy, **vars(args))
    row["sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    report = json.dumps(row, indent=2)
    print(report)
    if out:
        out.mkdir(parents=True, exist_ok=False)
        (out / "metrics.json").write_text(report + "\n")
        np.savez_compressed(out / "episodes.npz", **raw)


if __name__ == "__main__":
    main()
