"""Fly one or more frozen policies, score every episode and export preselected replays."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from . import amp, flight, geometry, policy, scenes
from . import physics as ph
from .viewer import visibility


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(style, x, u, target, obstacles, ref, gap):
    """Count the first colliding step once. Never score post-terminal states."""
    if not all(np.isfinite(arr).all() for arr in (x, u, target, ref, gap)):
        raise FloatingPointError("non-finite rollout")
    failed = np.flatnonzero(gap <= 0)
    n = int(failed[0]) + 1 if len(failed) else len(x)
    x, u, target, ref = x[:n], u[:n], target[:n], ref[:n]
    rel = target - x[:, :3]
    dist = np.linalg.norm(rel, axis=-1)
    forward = Rotation.from_quat(x[:, 3:7]).as_matrix()[:, :, 0]
    cos = np.sum(rel * forward, axis=1) / np.maximum(dist, 1e-8)
    inside, hidden = visibility(x, target, obstacles)
    metrics = geometry.measure(style, x, target)
    ok = int(not len(failed))
    metrics.update(
        complete=ok,
        passed=ok * int(metrics["geometry"]),
        valid=n,
        planned=len(gap),
        fov_lost=int((~inside).sum()),
        occluded=int(hidden.sum()),
        missed=int((hidden | ~inside).sum()),
        first2_lost=int((~inside[:101]).sum()),
        first2_valid=min(n, 101),
        min_gap=float(gap[:n].min()),
        frame_deg=float(np.rad2deg(np.arccos(np.clip(cos, -1, 1))).mean()),
        distance=float(dist.mean()),
        standoff_mae=float(np.abs(dist - 1).mean()),
        position_rmse=float(np.sqrt(np.mean(np.sum((x[:, :3] - ref[:, :3]) ** 2, -1)))),
        peak_speed=float(np.linalg.norm(x[:, 7:10], axis=-1).max()),
        subject_peak=float(np.linalg.norm(np.diff(target, axis=0), axis=-1).max(initial=0) / ph.DT),
        path_length=float(np.linalg.norm(np.diff(x[:, :3], axis=0), axis=-1).sum()),
        delta_action=float(np.mean((np.diff(u[: n - 1], axis=0) / [5.0, 4.0, 4.0, 3.0]) ** 2))
        if n > 2
        else 0.0,
    )
    return metrics


def summary(rows):
    def total(k):
        return sum(r[k] for r in rows)

    n = len(rows)
    stats = dict(
        episodes=n,
        complete=total("complete"),
        passed=total("passed"),
        valid=total("valid"),
        planned=total("planned"),
    )
    for name in ("fov_lost", "occluded", "missed"):
        stats[name + "_pct"] = 100 * total(name) / total("valid")
    stats["contact_pct"] = 100 * (n - total("complete")) / total("valid")
    stats["first2_lost_pct"] = 100 * total("first2_lost") / total("first2_valid")
    for key in (
        "position_rmse",
        "frame_deg",
        "distance",
        "standoff_mae",
        "delta_action",
        "tracking_fraction",
        "turns",
    ):
        stats[key] = total(key) / n
    for key in ("peak_speed", "subject_peak"):
        stats[key] = max(r[key] for r in rows)
    for key in ("sparc", "similarity"):
        use = [r[key] for r in rows if r[key + "_valid"]]
        stats[key + "_n"] = len(use)
        stats[key] = sum(use) / len(use) if use else None
    return stats


def simulate(
    s, style, seed, offset, weights, residual=None, *, save=(), out=None, label="", control=False
):
    params = policy.load(weights)
    if control:
        params["w3"] = params["w3"] * 0
        params["b3"] = params["b3"] * 0
    extra = amp.load(residual, style, weights) if residual else None
    x, u, gap = map(np.asarray, flight.fly(params, s, extra))
    rows = []
    for i in range(len(s.initial)):
        ep = i + offset
        row = dict(
            style=style,
            seed=seed,
            episode=ep,
            **score(
                style, x[:, i], u[:, i], s.target[:, i], s.obstacles[i], s.ref[:, i], gap[:, i]
            ),
        )
        rows.append(row)
        if ep in save:
            out.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                out / f"{style}-{seed}-{ep}.npz",
                x=x[:, i],
                u=u[:, i],
                target=s.target[:, i],
                ref=s.ref[:, i, :3],
                desired=s.ref[:, i],
                gap=gap[:, i],
                obstacles=s.obstacles[i],
                domain=s.domain[i],
                valid=np.arange(len(gap)) < row["valid"],
                dt=ph.DT,
                style=style,
                episode=ep,
                seed=seed,
                label=label,
                tracker_sha256=digest(weights),
                residual_sha256=digest(residual) if residual else "",
                control=control,
            )
    return rows


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--style", nargs="+", choices=scenes.STYLES, default=list(scenes.STYLES))
    ap.add_argument(
        "--weights", type=Path, help="defaults to rushfocus for track and base61 for styles"
    )
    ap.add_argument(
        "--shot-only", action="store_true", help="load short-window PPO weights from --amp-dir"
    )
    ap.add_argument("--loops", type=Path, default=Path("assets/models/loops.npz"))
    ap.add_argument(
        "--amp-dir", type=Path, help="parent of amp-STYLE/residual.npz, ignored for track"
    )
    ap.add_argument(
        "--control", action="store_true", help="feedback + feed-forward without learned terms"
    )
    ap.add_argument(
        "--fixed-radius", action="store_true", help="disable obstacle-dependent boom length"
    )
    ap.add_argument("--seed", type=int, default=91001)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument(
        "--count", type=int, default=20, choices=(0, 5, 10, 15, 20), help="track pillars"
    )
    ap.add_argument("--stress", type=float, default=1.0)
    ap.add_argument("--speed", type=float, default=4.0)
    ap.add_argument(
        "--path", choices=("random", "line", "eight", "stop", "climb"), default="random"
    )
    ap.add_argument(
        "--save", type=int, nargs="*", default=None, help="absolute episode IDs (default first)"
    )
    ap.add_argument("--out", type=Path, default=Path("outputs/demo"))
    args = ap.parse_args()
    if args.shot_only and not args.amp_dir:
        ap.error("--shot-only requires --amp-dir")
    run_name = "shot" if args.shot_only else "amp"
    if args.control and args.amp_dir:
        ap.error("--control and --amp-dir are mutually exclusive")
    save = [args.offset] if args.save is None else args.save
    if any(i not in range(args.offset, args.offset + args.episodes) for i in save):
        ap.error("--save outside evaluated range")
    out = args.out
    cfg = {
        **vars(args),
        "loops_sha256": digest(args.loops),
        "physics_sha256": digest(ph.PARAM_FILE),
    }
    stats = {}
    all_rows = []
    for style in args.style:
        name = "rushfocus" if style == "track" and not args.control else "base61"
        weights = args.weights or Path("assets/models") / name / "actor.npz"
        cfg[style + "_tracker"] = dict(path=str(weights), sha256=digest(weights))
        residual = (
            args.amp_dir / f"{run_name}-{style}/residual.npz"
            if args.amp_dir and style != "track"
            else None
        )
        if residual:
            cfg[f"{style}_sha256"] = digest(residual)
        s = scenes.batch(
            style,
            args.seed,
            args.episodes,
            args.seconds,
            count=args.count if style == "track" else 0,
            stress=args.stress,
            path=args.path,
            speed=args.speed,
            avoid=not args.fixed_radius,
            loops=args.loops,
            offset=args.offset,
        )
        rows = simulate(
            s,
            style,
            args.seed,
            args.offset,
            weights,
            residual,
            save=save,
            out=out / "flights",
            label=f"{args.path} · {weights.parent.name}" + (f" + {run_name}" if residual else ""),
            control=args.control,
        )
        stats[style] = summary(rows)
        print(style, json.dumps(stats[style]), flush=True)
        all_rows.extend(rows)
    write_csv(out / "episodes.csv", all_rows)
    (out / "summary.json").write_text(
        json.dumps(dict(config=cfg, stats=stats), default=str, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
