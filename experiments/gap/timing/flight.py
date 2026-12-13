"""Paired analytic 120 degree flights with timing and clipping diagnostics."""

import argparse
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from experiments.gap.followup.run import estimate, load
from zuanfeng import physics as ph
from zuanfeng import policy, task, vision

HERE = Path(__file__).resolve().parent
MODEL = Path("assets/comparison.npz")
WEIGHTS = HERE.parent / "native/weights"
BATCH = 128
SEED = 1713030
BANDS = {"normal": (0, 30), "steep": (65, 70)}
MODES = (
    "base",
    "outer_hold",
    "outer_zero",
    "outer_hidden",
    "center_hidden",
    "edge_hidden",
    "outer_once",
    "outer_action",
    "edge_once",
)
SENSORS = ("outer", "line", "center", "edge", "black", "passed", "outer_h", "outer_v")
HF = vision.WIDTH / (2 * vision.FOCAL)
VF = vision.HEIGHT / (2 * vision.FOCAL)
CORNERS = np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]], dtype=np.float32)


def corners(s: task.Scene, solid: bool) -> jax.Array:
    """Extreme LED points. The solid envelope includes both wall faces."""
    yz = (s.half[:, None, :] + vision.LED_WIDTH * (1 if solid else 0.5)) * jnp.asarray(CORNERS)
    x = jnp.full_like(yz[..., :1], task.WALL_HALF if solid else 0.0)
    pts = jnp.concatenate((x, yz), -1)
    if solid:
        pts = jnp.concatenate((pts, pts.at[..., 0].multiply(-1)), 1)
    return pts @ task.frame(s.roll)


def outside(ray: jax.Array, *, clamp: bool = False) -> tuple[jax.Array, jax.Array]:
    """Check continuous image boundaries using the rectified camera calibration."""
    depth = jnp.maximum(ray[..., 0], 0.04) if clamp else ray[..., 0]
    return (jnp.abs(ray[..., 1]) > HF * depth).any(-1), (jnp.abs(ray[..., 2]) > VF * depth).any(-1)


def masks(
    solid: jax.Array, line: jax.Array, x: jax.Array, rotation: jax.Array, rgb: jax.Array
) -> jax.Array:
    """Separate physical clipping, analytic projection, edge signal and blank frames."""
    eye = x[:, :3] + vision.OFFSET * rotation[:, :, 0]
    h, v = outside((solid - eye[:, None, :]) @ rotation)
    line_ray = (line - eye[:, None, :]) @ rotation
    a, b = outside(line_ray)
    c, d = outside(line_ray, clamp=True)
    lit = (0.45 * rgb[..., 1] + 0.55 * rgb[..., 2] - 0.5 * rgb[..., 0]) > 0.015
    edge = lit[:, 0].any(-1) | lit[:, -1].any(-1) | lit[:, :, 0].any(-1) | lit[:, :, -1].any(-1)
    black = ~lit.any((1, 2))
    passed = eye[:, 0] >= 0
    return jnp.stack((h | v, a | b, c | d, edge, black, passed, h, v), -1)


@jax.jit
def fly(actor: dict, p: dict, norm: tuple, s: task.Scene, mode: jax.Array) -> dict:
    """All arms share one compiled graph. Re-render from each arm's actual pose."""
    solid, line = corners(s, True), corners(s, False)
    batch = len(s.initial)

    def step(carry: tuple, i: jax.Array) -> tuple:
        x, last, h, prev, older, seen = carry
        rot = ph.rotation(x)
        rp = ph.angles(x)
        rgb = vision.render(x[:, :3], rot, s.roll, s.half, s.sensor_keys[i])
        sensor = masks(solid, line, x, rot, rgb)
        raw = vision.features(rgb)
        obs = policy._inputs(raw, rp, last)
        outer, center, edge = sensor[:, 0], sensor[:, 2], sensor[:, 3]
        cut = jnp.where((mode == 5) | (mode == 8), edge, jnp.where(mode == 4, center, outer))
        # Replace only a nonblank partial view. Never turn a post-passage black frame
        # into a missing camera packet. Keep the learned model on its own expert.
        use = cut & ~sensor[:, 4] & (i > 0) & (mode > 0)
        use = use & ((mode < 3) | (h[:, -1] == 4)) & ~(((mode == 6) | (mode == 8)) & seen)
        predicted = estimate(p, norm, h[:, :96], prev, older, obs[:, 8:])
        replacement = jnp.where(mode == 1, prev[:, :8], jnp.where(mode == 2, 0.0, predicted))
        visual = jnp.where(use[:, None], replacement, raw)
        u, hidden = policy.visual_step(actor, visual, rp, last, h)
        y, ticks = ph.step(x, last, u, s.disturbances[i])
        current = obs.at[:, :8].set(visual)
        nxt = y, u, hidden, current, jnp.where(i == 0, current, prev), seen | use
        return nxt, (ticks, u, sensor, use, rp[:, 1], rot)

    zero = jnp.zeros((batch, 14))
    init = (
        s.initial,
        jnp.broadcast_to(ph.NEUTRAL, (batch, 4)),
        policy.empty_history(actor, batch),
        zero,
        zero,
        jnp.zeros(batch, bool),
    )
    carry, (ticks, u, sensor, use, pitch, rot) = jax.lax.scan(step, init, jnp.arange(task.N))
    states = ticks.reshape(-1, batch, 17)
    overlap, margin = task.geometry(states, s.roll, s.half)
    score = task.assess(ticks, s)
    ground = states[..., 2] <= -1.5 + jnp.abs(ph.rotation(states)[..., 2, :]) @ task.BOX
    return dict(
        states=states,
        u=u,
        sensor=sensor,
        use=use,
        pitch=pitch,
        rot=rot,
        roll=s.roll,
        eye=jnp.concatenate((s.initial[None, :, :3], ticks[:-1, -1, :, :3]))
        + vision.OFFSET * rot[..., 0],
        corners=solid,
        route=carry[2][:, -1] - 1,
        overlap=overlap,
        hit=overlap & (margin <= 0),
        ground=ground,
        **score,
    )


def first(mask: np.ndarray, offset: int = 0) -> np.ndarray:
    """Return the first index, with -1 reserved for no event."""
    return np.where(mask.any(0), mask.argmax(0) + offset, -1).astype(np.int16)


def pack(mask: np.ndarray) -> np.ndarray:
    """Pack a time-major 32-frame mask per episode in chronological bit order."""
    return np.packbits(mask.T, axis=-1, bitorder="little")


def counterfactual(d: dict, target: float | None) -> np.ndarray:
    """Project the original LEDs from the same eye, changing camera pitch only."""
    rot = d["rot"].astype(np.float64)
    if target is not None:
        roll = np.arctan2(rot[..., 2, 1], rot[..., 2, 2])
        yaw = np.arctan2(rot[..., 1, 0], rot[..., 0, 0])
        sr, cr, sy, cy = np.sin(roll), np.cos(roll), np.sin(yaw), np.cos(yaw)
        sp, cp = np.sin(np.deg2rad(target)), np.cos(np.deg2rad(target))
        R = np.empty_like(rot)
        R[..., 0, 0] = cy * cp
        R[..., 0, 1] = cy * sp * sr - sy * cr
        R[..., 0, 2] = cy * sp * cr + sy * sr
        R[..., 1, 0] = sy * cp
        R[..., 1, 1] = sy * sp * sr + cy * cr
        R[..., 1, 2] = sy * sp * cr - cy * sr
        R[..., 2, 0] = -sp
        R[..., 2, 1] = cp * sr
        R[..., 2, 2] = cp * cr
        rot = R
    rays = (d["corners"][None] - d["eye"][:, :, None, :]) @ rot
    h, v = outside(rays)
    return h | v


def baseline(d: dict, key: int) -> dict:
    """Store physical timings as one-based tick indices and sensor timings as masks."""
    assert d["valid"].all()
    assert not np.any(d["sensor"][:, :, 5] & ~d["sensor"][:, :, 4])
    assert not d["sensor"][0].any()
    hit = first(d["hit"], 1)
    touch = first(d["overlap"], 1)
    np.testing.assert_array_equal(d["event_tick"], np.where(hit > 0, hit, touch))
    np.testing.assert_array_equal(d["collision"], hit > 0)
    rows = {
        "key": np.full(BATCH, key, np.int32),
        "roll": np.degrees(d["roll"]),
        "expert": d["route"].astype(np.int8),
        "overlap": touch,
        "hit": hit,
        "ground": first(d["ground"], 1),
        "success": d["success"],
        "passed": d["passed"],
        "margin_mm": 1000 * d["margin"],
        "pitch_deg": np.degrees(d["pitch"].T).astype(np.float16),
        "distance_mm": np.rint(-d["eye"][..., 0].T * 1000).astype(np.int16),
    }
    for i, sensor in enumerate(SENSORS):
        rows[f"bits_{sensor}"] = pack(d["sensor"][:, :, i])
    assert np.count_nonzero(counterfactual(d, None) != d["sensor"][:, :, 0]) <= 1
    for target in [0, 20, -20, 40, -40, 50, -50]:
        rows[f"pitch_{target}"] = pack(counterfactual(d, target))
    return rows


def compare(base: dict, other: dict, mode: str) -> dict:
    """Confirm that commands and all physics ticks remain identical until causally allowed."""
    np.testing.assert_array_equal(base["route"], other["route"])
    triggered = first(other["use"])
    start = np.where(triggered < 0, task.N, triggered)
    pre = np.arange(task.N)[:, None] < start
    np.testing.assert_array_equal(base["u"][pre], other["u"][pre])
    # No new command is used for the first four substeps. The yaw reaction
    # torque can alter orientation on the fifth. Position needs one more tick.
    t = np.arange(1, task.N * ph.TICKS + 1)[:, None]
    wait = t <= start * ph.TICKS + ph.DELAY
    np.testing.assert_array_equal(base["states"][wait], other["states"][wait])
    pos_wait = t <= start * ph.TICKS + ph.DELAY + 1
    np.testing.assert_array_equal(base["states"][pos_wait, :3], other["states"][pos_wait, :3])
    assert other["valid"].all()
    return {
        mode + "_success": other["success"],
        mode + "_use": pack(other["use"]),
        mode + "_hit": first(other["hit"], 1),
        mode + "_margin_mm": 1000 * other["margin"],
        mode + "_first_action_change": first((base["u"] != other["u"]).any(-1)),
        mode + "_first_pose_change": first(
            (base["states"][:, :, :7] != other["states"][:, :, :7]).any(-1), 1
        ),
    }


def main() -> None:
    """Collect all paired baseline and intervention traces."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batches", type=int, default=32)
    p.add_argument("--output", type=Path, default=HERE / "work")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    actor = policy.load_policy(MODEL)
    assert not policy.is_rate(actor) and vision.HFOV_DEG == 120 and task.N == 32
    np.testing.assert_array_equal(actor["thresholds"], [35, 50, 59])
    hidden = WEIGHTS / "seed911-weight10.npz"
    action = WEIGHTS / "seed911-weight0.npz"
    params = {f: load(f) for f in (action, hidden)}
    info = {
        "jax": jax.__version__,
        "backend": jax.default_backend(),
        "batch": BATCH,
        "seed": SEED,
        "batches": args.batches,
        "bands": BANDS,
        "delay": ph.DELAY,
        "ticks": ph.TICKS,
        "sha256": {
            str(f.name): hashlib.sha256(f.read_bytes()).hexdigest() for f in (MODEL, hidden, action)
        },
    }
    print(info, flush=True)
    (args.output / "settings.json").write_text(json.dumps(info, indent=2) + "\n")
    for name, (lo, hi) in BANDS.items():

        @jax.jit
        def draw(key: jax.Array) -> task.Scene:
            return task.sample(key, BATCH, min_roll=lo, max_roll=hi)

        groups = []
        for j in range(args.batches):
            key = SEED + j
            s = draw(jax.random.key(key))

            def run(mode: int) -> dict:
                weights = params[action if mode == 7 else hidden]
                return jax.device_get(fly(actor, *weights, s, jnp.asarray(mode)))

            orig = run(0)
            row = baseline(orig, key)
            for mode, k in enumerate(MODES[1:], 1):
                if name == "normal" and mode > 2:
                    continue
                row.update(compare(orig, run(mode), k))
            groups.append(row)
            print(name, j, key, int(row["success"].sum()), np.unique(row["expert"]), flush=True)
        records = {k: np.concatenate([r[k] for r in groups]) for k in row}
        np.savez_compressed(args.output / f"{name}.npz", **records)


if __name__ == "__main__":
    main()
