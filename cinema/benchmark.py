"""Paired flight suites. Preserve every denominator and every failed episode."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import jax
import numpy as np

from . import evaluate as ev
from . import scenes

SUITES = ("styles", "pillars", "stress", "transfer", "ablation")
SEEDS = (91001, 91002)
SELECTED = "rushfocus"
STRESS = (("random", 6.0), ("stop", 4.0), ("climb", 5.0))


def plans(group):
    """(style, path, pillars, speed, stress, seconds, n, models) per seed."""
    if group == "styles":
        for style in scenes.STYLES[1:]:
            yield style, "random", 0, 4.0, 1.0, 30, 64, ("base61", "amp", "shot")
    elif group == "pillars":
        for count in (5, 10, 15, 20):
            yield "track", "random", count, 4.0, 1.0, 80, 64, ("selected", "fixed", "hard61")
    elif group == "stress":
        for path, speed in STRESS:
            yield "track", path, 20, speed, 1.5, 30, 32, ("hard61", "track32", "selected")
    elif group == "transfer":
        for style in scenes.STYLES[1:]:
            yield style, "climb", 0, 5.0, 2.0, 30, 32, ("base61", "hard61", "hard62", "amp")
    elif group == "ablation":
        for style in ("track", "powerloop", "corkscrew"):
            yield (
                style,
                "eight",
                20 if style == "track" else 0,
                4.0,
                2.0,
                30,
                32,
                ("control", "base61", "jepa61", "hard61", "hard62"),
            )


def models(root, style, name, selected):
    actor = "base61" if name in ("control", "amp", "shot") else name
    if name in ("fixed", "selected"):
        actor = selected
    residual = root / f"{name}-{style}/residual.npz" if name in ("amp", "shot") else None
    return root / actor / "actor.npz", residual


def run(args):
    root = args.models
    paths = sorted(root.rglob("*.npz"))
    hashes = {str(f.relative_to(root)): ev.digest(f) for f in paths}
    meta = dict(
        selected=args.selected,
        checkpoints=hashes,
        device=str(jax.devices()[0]),
        physics=ev.digest(ev.ph.PARAM_FILE),
        jax=jax.__version__,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "frozen.json").write_text(json.dumps(meta, indent=2) + "\n")
    for group in args.group:
        reports = []
        for seed in SEEDS:
            for style, path, count, speed, stress, seconds, n, names in plans(group):
                options = dict(
                    count=count, stress=stress, path=path, speed=speed, loops=root / "loops.npz"
                )
                s = scenes.batch(style, seed, n, seconds, **options)
                for name in names:
                    src = s
                    if name == "fixed":
                        src = scenes.batch(style, seed, n, seconds, avoid=False, **options)
                        # Same target, layout, domain and relative reset noise. Boom command differs.
                        np.testing.assert_array_equal(src.target, s.target)
                        np.testing.assert_array_equal(src.obstacles, s.obstacles)
                        np.testing.assert_array_equal(src.domain, s.domain)
                    weights, residual = models(root, style, name, args.selected)
                    rows = ev.simulate(
                        src, style, seed, 0, weights, residual, control=name == "control"
                    )
                    for row in rows:
                        reports.append(
                            dict(
                                group=group,
                                model=name,
                                path=path,
                                count=count,
                                speed=speed,
                                stress=stress,
                                **row,
                            )
                        )
                    stats = ev.summary(rows)
                    print(
                        group,
                        seed,
                        style,
                        path,
                        count,
                        name,
                        stats["complete"],
                        stats["passed"],
                        round(stats["fov_lost_pct"], 3),
                        flush=True,
                    )
        ev.write_csv(args.out / f"{group}.csv", reports)
    if hashes != {str(f.relative_to(root)): ev.digest(f) for f in paths}:
        raise RuntimeError("weights changed during evaluation")


def read(file):
    with file.open() as stream:
        for row in csv.DictReader(stream):
            yield {
                k: v
                if k in ("group", "model", "style", "path")
                else float(v)
                if "." in v or "e" in v
                else int(v)
                for k, v in row.items()
            }


def summarize(folder, merge=False, source=None):
    """Check sample identities and totals against the fixed protocol before aggregating."""
    if source:
        rows = list(read(source))
    else:
        rows = []
        for group in SUITES:
            rows.extend(read(folder / f"{group}.csv"))
    groups = defaultdict(list)
    for r in rows:
        key = tuple(r[k] for k in ("group", "style", "path", "count", "speed", "stress", "model"))
        if not (
            0 < r["valid"] <= r["planned"] and r["passed"] == r["complete"] * int(r["geometry"])
        ):
            raise ValueError(f"inconsistent episode {key}")
        groups[key].append(r)
    summary = []
    for group in SUITES:
        for style, path, count, speed, stress, seconds, n, names in plans(group):
            for name in names:
                items = groups.pop((group, style, path, count, speed, stress, name))
                if sorted((r["seed"], r["episode"], r["planned"]) for r in items) != [
                    (seed, i, 50 * seconds + 1) for seed in SEEDS for i in range(n)
                ]:
                    raise ValueError(f"missing or duplicate episode in {group}")
                row = dict(
                    group=group,
                    style=style,
                    path=path,
                    count=count,
                    speed=speed,
                    stress=stress,
                    model=name,
                    **ev.summary(items),
                )
                summary.append(row)
                print(
                    group,
                    style,
                    path,
                    count,
                    name,
                    row["complete"],
                    row["passed"],
                    row["episodes"],
                    *[round(row[k], 4) for k in ("fov_lost_pct", "position_rmse", "frame_deg")],
                )
    if groups:
        raise ValueError("unexpected groups")
    ev.write_csv(folder / "summary.csv", summary)
    if merge:
        ev.write_csv(folder / "episodes.csv", rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", type=Path, default=Path("assets/models"))
    ap.add_argument("--selected", default=SELECTED)
    ap.add_argument("--out", type=Path, default=Path("outputs/benchmark"))
    ap.add_argument("--group", nargs="+", choices=SUITES, default=SUITES)
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--from-csv", type=Path, help="Recompute summaries without flying")
    args = ap.parse_args()
    if args.from_csv:
        summarize(args.out, source=args.from_csv)
        return
    if not args.summarize:
        run(args)
    if args.summarize or tuple(args.group) == SUITES:
        summarize(args.out, merge=True)


if __name__ == "__main__":
    main()
