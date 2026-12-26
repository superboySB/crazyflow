"""Paired, known-goal navigation with one scorer for all sensors and controllers."""

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path

import jax
import numpy as np

from crazyflow import physics

from . import analyze, evaluate, flight, model, routes, splat, world

ROOT = Path("assets/rgb_yopo")
BATCH = 16
RGB = ROOT / "model/policy.npz"
ROBUST = ROOT / "robust/policy.npz"
MATERIAL = ROOT / "material/policy.npz"
VISUAL = {
    "robust": (ROBUST, "ray", 3.0),
    "robust15": (ROBUST, "ray", 1.5),
    "robust_shade": (ROBUST, "shade", 3.0),
    "robust_matte": (ROBUST, "matte", 3.0),
    "robust_splat": (ROBUST, "splat", 3.0),
    "rgb": (RGB, "ray", 3.0),
    "rgb15": (RGB, "ray", 1.5),
    "shade": (RGB, "shade", 3.0),
    "matte": (RGB, "matte", 3.0),
    "splat": (RGB, "splat", 3.0),
    "teacher": (ROOT / "model/expert.npz", "ray", 3.0),
    "material": (MATERIAL, "ray", 3.0),
    "material_matte": (MATERIAL, "matte", 3.0),
    "material_shade": (MATERIAL, "shade", 3.0),
    "material_splat": (MATERIAL, "splat", 3.0),
}
DEPTH = {
    # (50 epochs instead of two stages, nominal speed, spatial scale)
    "yopo5": (False, 3.0, 0.5),
    "yopo5_15": (False, 1.5, 0.5),
    "epoch50_5": (True, 3.0, 0.5),
    "yopo": (False, 3.0, 1.0),
    "yopo15": (False, 1.5, 1.0),
    "epoch50": (True, 3.0, 1.0),
}
# Keep the original 384-map evaluation fixed. The later material models
# belong to an independent set of eight new families.
CASES = (
    "robust",
    "robust15",
    "robust_shade",
    "robust_matte",
    "robust_splat",
    "rgb",
    "rgb15",
    "shade",
    "matte",
    "splat",
    "teacher",
    "ppo",
    "scale",
    "jepa",
    "bc",
    "yopo5",
    "yopo5_15",
    "epoch50_5",
    "yopo",
    "epoch50",
)
CONFIRM = (
    "material",
    "material_matte",
    "robust",
    "robust_matte",
    "ppo",
    "scale",
    "yopo5",
    "jepa",
    "bc",
    "material_shade",
    "material_splat",
    "rgb",
    "shade",
    "matte",
    "splat",
    "robust_shade",
    "robust_splat",
)


def adapter(name):
    if name == "ppo":
        from . import ppo_tof

        return ppo_tof.WEIGHT, ppo_tof.make()
    if name in DEPTH:
        from . import depth_yopo as yopo

        last, speed, scale = DEPTH[name]
        weight = yopo.WEIGHT if last else yopo.DEFAULT
        return weight, yopo.make(speed, weight, scale)
    from . import scale_tof as scale

    weight = {"scale": scale.WEIGHT, "jepa": scale.PAIRED, "bc": scale.BC}[name]
    return weight, scale.make(weight)


def visual(name, override):
    weight, camera, speed = VISUAL[name]
    weight = override or weight
    mode = "depth" if name == "teacher" else "rgb"
    params = model.load(weight, (mode, "plan"))
    steps = flight.make_step(speed, camera, mode)

    def run(start, goal, boxes, group):
        scene = boxes
        if camera == "splat":
            maps = [splat.from_boxes(b, r.seed, count=8192) for b, r in zip(boxes, group)]
            scene = jax.tree.map(lambda *xs: np.stack(xs), *maps)
        recordings = flight.rollout(
            steps, params, start, goal, boxes, scene, group[0].seconds, routes.TOLERANCE
        )
        return [
            dict(
                t, mode=mode, camera=camera, speed=speed, scene=r.family, seed=r.seed, boxes=r.boxes
            )
            for t, r in zip(recordings, group, strict=True)
        ]

    return weight, run


@jax.jit
def distances(boxes, points):
    return jax.vmap(world.clearance)(boxes, points)


def score(route, ticks, clearance):
    """First terminal tick, with a contact taking precedence over arrival."""
    points = ticks[:, :3]
    distance = np.linalg.norm(points - route.goal, axis=-1)
    event = np.flatnonzero((clearance <= 0) | (distance <= routes.TOLERANCE))
    n = event[0] + 1 if len(event) else len(points)
    if not len(event) and n != round(route.seconds / physics.H):
        raise ValueError("Incomplete flight")
    if not np.isfinite(ticks[:n]).all() or not np.isfinite(clearance[:n]).all():
        raise FloatingPointError("Invalid physical state")
    result = "timeout" if not len(event) else "collision" if clearance[n - 1] <= 0 else "success"
    path = np.vstack((route.start, points[:n])).astype(float)
    length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    direct = np.linalg.norm(route.goal.astype(float) - route.start)
    efficiency = min(1.0, (direct - routes.TOLERANCE) / max(length, 1e-9))
    row = dict(
        family=route.family,
        seed=route.seed,
        layout=route.fingerprint,
        distance="short" if route.short else "long",
        blocked=int(route.blocked),
        result=result,
        ticks=n,
        seconds=round(n * physics.H, 6),
        direct_m=round(direct, 7),
        length_m=round(length, 7),
        efficiency=round(efficiency, 8) if result == "success" else 0,
        clearance_m=float(clearance[:n].min()),
        closest_m=float(distance[:n].min()),
        trace=sha256(ticks[:n, :17].astype("<f4").tobytes()).hexdigest(),
    )
    return row


def evaluate_case(name, group_list, out, override):
    camera = name in VISUAL
    weight, run = visual(name, override) if camera else adapter(name)
    rows = []
    folder = out / name
    folder.mkdir()
    for j in range(0, len(group_list), BATCH):
        group = group_list[j : j + BATCH]
        start, goal, boxes = routes.batch(group)
        seconds = group[0].seconds
        if camera:
            logs = run(start, goal, boxes, group)
            states = [log["ticks"][:, :17] for log in logs]
            points = np.zeros((len(group), seconds * 150, 3), "f")
            for p, state in zip(points, states):
                p[: len(state)] = state[:, :3]
        else:
            states = np.asarray(run(start, goal, boxes, seconds))
            if states.shape != (len(group), seconds * 150, 17):
                raise ValueError("Wrong rollout shape")
            points = states[:, :, :3]
        gaps = np.asarray(distances(boxes, points))
        for i, (r, ticks, d) in enumerate(zip(group, states, gaps, strict=True)):
            row = score(r, ticks, d[: len(ticks)])
            if camera and (row["result"] != logs[i]["result"] or row["ticks"] != len(ticks)):
                raise ValueError("Scorer disagrees with flight log")
            rows.append(dict(policy=name, **row))
            if r.seed % 1000 < 2:
                trace = (
                    logs[i]
                    if camera
                    else dict(
                        ticks=ticks[: row["ticks"]], boxes=r.boxes, goal=r.goal, start=r.start
                    )
                )
                np.savez_compressed(folder / f"{r.family}-{r.seed}.npz", **trace)
        if len(rows) % routes.COUNT == 0:
            last = rows[-routes.COUNT :]
            print(
                name,
                r.family,
                *(
                    sum(t["result"] == outcome for t in last)
                    for outcome in ("success", "collision", "timeout")
                ),
                flush=True,
            )
    analyze.write(folder / "episodes.csv", rows)
    print(
        name,
        len(rows),
        "success",
        sum(t["result"] == "success" for t in rows),
        "collisions",
        sum(t["result"] == "collision" for t in rows),
        "efficiency",
        round(np.mean([t["efficiency"] for t in rows]), 4),
        flush=True,
    )
    return rows, evaluate.digest(weight)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", required=True, choices=routes.PARTITIONS)
    p.add_argument(
        "--cases", nargs="+", choices=tuple(dict.fromkeys(CASES + CONFIRM + tuple(DEPTH)))
    )
    p.add_argument("--model", type=Path, help="Override the weights for one RGB configuration")
    args = p.parse_args()
    if not args.cases:
        args.cases = CONFIRM if args.split == "confirm" else CASES
    if args.model and any(c not in VISUAL or c == "teacher" for c in args.cases):
        p.error("--model requires only RGB cases")
    args.out.mkdir(parents=True, exist_ok=False)
    group = routes.routes(args.split)
    manifest = dict(
        split=args.split,
        batch=BATCH,
        ticks_hz=150,
        tolerance=routes.TOLERANCE,
        radius=world.RADIUS,
        seconds=[25, 50],
        jax=jax.__version__,
        device=jax.devices()[0].device_kind,
        precision=jax.config.jax_default_matmul_precision,
        flags=os.environ.get("XLA_FLAGS", ""),
        physics=evaluate.digest(physics.PARAM_FILE),
        weights={},
    )
    rows = []
    for case in args.cases:
        result, digest = evaluate_case(case, group, args.out, args.model)
        rows.extend(result)
        manifest["weights"][case] = digest
        (args.out / "protocol.json").write_text(json.dumps(manifest, indent=2) + "\n")
    analyze.write(args.out / "episodes.csv", rows)


if __name__ == "__main__":
    main()
