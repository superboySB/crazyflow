"""Paired direct policy evaluation on unseen Ruckig maps or held-out shot families."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from . import direct, geometry, paper_metrics, paper_scenes, scenes
from . import physics as ph


def summarize(rows):
    def total(k):
        return sum(r[k] for r in rows)

    result = dict(
        episodes=len(rows),
        complete=total("complete"),
        geometry_success=total("geometry_success"),
        valid=total("valid"),
        planned=total("planned"),
    )
    for k in ("obstacle_contact", "subject_contact", "boundary", "unclassified"):
        result[k] = total(k)
    for k in ("failure", "failure_sum", "fov_lost", "occluded", "missed", "collision", "framed"):
        result[k + "_pct"] = 100 * total(k) / max(total("valid"), 1)
    result["visible_budget_pct"] = 100 * (total("valid") - total("missed")) / total("planned")
    for k in ("distance", "frame_deg", "standoff_mae", "mean_speed", "excess_distance"):
        result[k] = sum(r[k] * r["valid"] for r in rows) / max(total("valid"), 1)
    for k in ("sparc", "similarity"):
        result[k + "_valid"] = int(total(k + "_valid"))
        result[k] = sum(r[k] * r[k + "_valid"] for r in rows) / max(total(k + "_valid"), 1)
    result["peak_speed"] = max(r["peak_speed"] for r in rows)
    return {k: round(v, 6) if isinstance(v, float) else v for k, v in result.items()}


def save_episode(path, scene, x, u, gap, i, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    n = row["valid"]
    commands = u[:, i].copy()
    commands[n:] = commands[n - 1] if n else np.asarray(ph.HOVER)
    np.savez_compressed(
        path,
        x=x[:, i],
        u=commands,
        target=scene.target[:, i],
        obstacles=scene.obstacles[i],
        gap=gap[:, i],
        valid=np.arange(len(gap)) <= n,
        dt=ph.DT,
        style=row["style"],
        seed=row["seed"],
        episode=row["episode"],
        policy=row["model"],
        label=f"{row['path']} · {row['count']} pillars · {row['speed']:g} m/s",
    )


def run(p, mode, scene, meta, save, folder, offset, follow=None, follow_mode=None, switch=None):
    x, u, gap = map(np.asarray, direct.fly(p, scene, mode, follow, follow_mode, switch))
    stats = paper_metrics.score(x, u, gap, scene.target, scene.obstacles)
    rows = []
    for i in range(len(scene.initial)):
        row = {**meta, "episode": i + offset, **{k: v[i].item() for k, v in stats.items()}}
        n = row["valid"] + 1
        motion = geometry.measure(meta["style"], x[:n, i], scene.target[:n, i])
        row.update(motion)
        row["geometry_success"] = int(row["complete"] and motion["geometry"])
        if i + offset in save:
            save_episode(folder / f"{i + offset:04d}.npz", scene, x, u, gap, i, row)
        rows.append(row)
    return rows


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("models", nargs="+", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--seed", type=int, default=71819)
    ap.add_argument("--seconds", type=float, default=80.0)
    ap.add_argument("--speed", type=float, nargs="+", default=[4.0])
    ap.add_argument("--count", type=int, nargs="+", default=[20])
    ap.add_argument(
        "--path", choices=["ruckig", "random", "line", "stop", "eight", "climb"], default="ruckig"
    )
    ap.add_argument("--stress", type=float, default=1.0)
    ap.add_argument(
        "--save", type=int, nargs="*", default=[0], help="absolute episode IDs to store as NPZ"
    )
    ap.add_argument("--follow", type=Path, help="optional direct track actor after a style shot")
    ap.add_argument("--cut", type=float, help="shot length in seconds before switching to --follow")
    args = ap.parse_args(argv)
    follow = follow_mode = switch = None
    if args.follow is not None:
        follow, follow_mode, style = direct.load(args.follow)
        if style != "track" or args.cut is None or not 0 < args.cut < args.seconds:
            ap.error("--follow requires a track policy and --cut within this flight")
        switch = round(args.cut / ph.DT)
        if not np.isclose(switch * ph.DT, args.cut):
            ap.error("cut must be on a 50 Hz tick")
    elif args.cut is not None:
        ap.error("--cut requires --follow")
    if min(args.batch, args.episodes) < 1 or args.offset < 0:
        ap.error("invalid batch or episode range")
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    inputs = {
        m.parent.name + ("" if m.name == "actor.npz" else "-" + m.stem): m for m in args.models
    }
    if len(inputs) != len(args.models):
        ap.error("use separate run names for each actor")
    frozen = dict(
        args=vars(args),
        weights={k: digest(v) for k, v in inputs.items()},
        physics=digest(ph.PARAM_FILE),
    )
    if args.follow:
        frozen["follow_sha256"] = digest(args.follow)
    (out / "manifest.json").write_text(json.dumps(frozen, default=str, indent=2) + "\n")
    models = {k: direct.load(v) for k, v in inputs.items()}
    all_rows, summaries = [], []
    for speed in args.speed:
        for count in args.count:
            groups = {name: [] for name in models}
            for start in range(0, args.episodes, args.batch):
                offset = start + args.offset
                batch = min(args.batch, args.episodes - start)
                pool = {}
                for name, (p, mode, style) in models.items():
                    if style not in pool:
                        if args.path == "ruckig":
                            if style != "track":
                                ap.error("use --path random, --count 0 for style-specific spawns")
                            scene = paper_scenes.batch(
                                args.seed, batch, args.seconds, count, speed, args.stress, offset
                            )
                        else:
                            scene = scenes.batch(
                                style,
                                args.seed,
                                batch,
                                args.seconds,
                                count=count,
                                stress=args.stress,
                                path=args.path,
                                speed=speed,
                                offset=offset,
                            )._replace(ref=None)
                        pool[style] = scene
                    meta = dict(
                        model=name
                        if not args.follow
                        else f"{name}+{args.follow.parent.name}@{args.cut:g}s",
                        style=style,
                        mode=mode,
                        seed=args.seed,
                        path=args.path,
                        count=count,
                        speed=speed,
                        stress=args.stress,
                    )
                    folder = out / "flights" / f"{name}-{speed:g}-{count}"
                    groups[name].extend(
                        run(
                            p,
                            mode,
                            pool[style],
                            meta,
                            args.save,
                            folder,
                            offset,
                            follow,
                            follow_mode,
                            switch,
                        )
                    )
            for name, rows in groups.items():
                meta = {
                    k: rows[0][k]
                    for k in ("model", "style", "mode", "seed", "path", "count", "speed", "stress")
                }
                summary = {**meta, **summarize(rows)}
                print(json.dumps(summary), flush=True)
                summaries.append(summary)
                all_rows.extend(rows)
            write_csv(out / "episodes.csv", all_rows)
            write_csv(out / "summary.csv", summaries)


if __name__ == "__main__":
    main()
