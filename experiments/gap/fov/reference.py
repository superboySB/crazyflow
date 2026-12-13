"""Classify early field-of-view truncation on fixed unmodified wide-camera flights."""

import argparse
import itertools
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from experiments.gap.followup.run import teacher
from experiments.gap.run import scene
from zuanfeng import physics, policy, task, vision


@jax.jit
def trace(actor: policy.Params, key: Array) -> tuple[Array, ...]:
    """Record 128 wide-camera flights for geometric tests at fixed camera poses."""
    s = scene(key, 128, False)

    def step(
        state: tuple[Array, Array, Array], i: Array
    ) -> tuple[tuple[Array, Array, Array], tuple[Array, Array, Array]]:
        x, last, h = state
        rot = physics.rotation(x)
        rgb = vision.render(x[:, :3], rot, s.roll, s.half, s.sensor_keys[i])
        q = vision.features(rgb)
        u, h = policy._act(actor, policy._inputs(q, physics.angles(x), last), h)
        y, ticks = physics.step(x, last, u, s.disturbances[i])
        return (y, u, h), (ticks, rot, x[:, :3] + vision.OFFSET * rot[:, :, 0])

    state = (
        s.initial,
        jnp.broadcast_to(physics.NEUTRAL, (128, 4)),
        policy.empty_history(actor, 128),
    )
    _, (ticks, rot, eye) = jax.lax.scan(step, state, jnp.arange(task.N))
    contact, _ = task.geometry(ticks.reshape((-1, 128, 17)), s.roll, s.half)
    return rot, eye, task.frame(s.roll), contact.argmax(0) + 1, task.assess(ticks, s)["success"]


def no_pitch(rot: np.ndarray) -> np.ndarray:
    """Set Euler pitch to zero, keep the same optical centre, roll and yaw."""
    a = np.arctan2(rot[..., 2, 1], rot[..., 2, 2])
    c = np.arctan2(rot[..., 1, 0], rot[..., 0, 0])
    ca, sa, cc, sc = np.cos(a), np.sin(a), np.cos(c), np.sin(c)
    z = np.zeros_like(a)
    return np.stack([cc, -sc * ca, sc * sa, sc, cc * ca, -cc * sa, z, sa, ca], -1).reshape(
        rot.shape
    )


def apparent(
    rot: np.ndarray, eye: np.ndarray, basis: np.ndarray, span: float, ratio: float = 4 / 3
) -> np.ndarray:
    """Find the minimum horizontal half-angle tangent containing the LED envelope.

    Span scales the clear opening width. Ratio converts the vertical constraint
    to horizontal units. A corner at or behind the 5 mm near plane gives infinity.
    """
    box = np.array(list(itertools.product((-1, 1), repeat=3))) * np.array(
        [
            task.WALL_HALF,
            task.WIDTH * span / 2 + vision.LED_WIDTH,
            task.HEIGHT / 2 + vision.LED_WIDTH,
        ]
    )
    points = box @ basis
    rays = (points[None] - eye[:, :, None, :]) @ rot
    x, y, z = np.moveaxis(rays, -1, 0)
    size = np.maximum(np.abs(y), np.abs(z) * ratio)
    return np.where(x > 0.005, size / np.maximum(x, 0.005), np.inf).max(-1)


def classify(actor: policy.Params, key: int, d455: bool = False) -> dict[str, np.ndarray]:
    """Compare early clipping at the recorded pose, zero pitch and a wider aperture.

    All projections use the same wide-camera trajectory. Only the original
    trajectory has an observed flight outcome.
    """
    ratio = np.tan(np.deg2rad(43.5)) / np.tan(np.deg2rad(29)) if d455 else 4 / 3
    rot, eye, basis, contact, ok = map(np.asarray, trace(actor, jax.random.key(key)))
    limited = apparent(rot, eye, basis, 1.0, ratio)
    level = apparent(no_pitch(rot), eye, basis, 1.0, ratio)
    larger = apparent(rot, eye, basis, 1.5, ratio)
    tick = np.arange(32)[:, None] * 6
    # A 120 ms lead time leaves three complete control periods before first overlap.
    early = tick + 18 <= contact
    pitch = np.rad2deg(np.arcsin(-rot[..., 2, 0]))
    columns = dict(
        first_tick=contact, success=ok, peak_pitch=np.max(np.where(early, abs(pitch), 0.0), axis=0)
    )
    for w in (87,) if d455 else (80, 48, 40, 32, 24):
        limit = np.tan(np.deg2rad(43.5)) if d455 else w * np.sqrt(3.0) / 80
        clipped = (limited > limit) & early
        # The early window restricts the initial clipping event only. Require the
        # entire frame to fit again while a new command can still affect passage.
        recovered = (
            np.maximum.accumulate(clipped, 0) & (limited <= limit) & ((tick + 4) < contact)
        ).any(0)
        first = np.where(clipped.any(0), clipped.argmax(0), -1)
        never = ~clipped.any(0)
        subset = {
            "early": clipped.any(0),
            "regain": recovered,
            "first": first,
            "frames": clipped.sum(0),
            "level": ((level > limit) & early).any(0),
            "pitch_only": (clipped & (level <= limit)).any(0),
            "large": ((larger > limit) & early).any(0),
            "pitch": np.where(never, 0.0, pitch[first, np.arange(128)]),
        }
        columns.update({f"w{w}-{k}": v for k, v in subset.items()})
    return columns


def main() -> None:
    """Save per-flight visibility diagnostics for 32 batches of wide-view trajectories."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--map", type=int, default=671310)
    ap.add_argument("--d455", action="store_true")
    args = ap.parse_args()
    d455 = args.d455
    if args.output.exists():
        raise FileExistsError(args.output)
    actor = teacher()
    runs = [classify(actor, args.map + i, d455) for i in range(32)]
    data = {k: np.concatenate([row[k] for row in runs]) for k in runs[0]}
    args.output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(args.output, **data)
    for w in (87,) if d455 else (80, 48, 40, 32, 24):
        values = {
            k: int(data[f"w{w}-{k}"].sum())
            for k in ("early", "regain", "pitch_only", "level", "large")
        }
        first = data[f"w{w}-first"]
        where = first >= 0
        if where.any():
            print(
                w,
                values,
                "first (median)",
                np.median(first[where]),
                "pitch",
                np.median(abs(data[f"w{w}-pitch"][where])),
            )
        else:
            print(w, values)


if __name__ == "__main__":
    main()
