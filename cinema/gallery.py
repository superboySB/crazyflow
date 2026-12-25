"""Regenerate the published offline gallery from frozen models and held-out scene IDs."""

import argparse
import os
import sys
from pathlib import Path

from . import benchmark, evaluate, infer, scenes, viewer

ORDER = ("powerloop", "corkscrew", "approach", "orbit")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/gallery"))
    parser.add_argument("--models", type=Path, default=Path("assets/models"))
    parser.add_argument("--episodes", type=Path, default=Path("assets/results/episodes.csv"))
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    rows = list(benchmark.read(args.episodes))
    ids = []
    for style in ORDER:
        ids.append(("styles", "base61", style, "random", 91001, 0))
    ids.append(("pillars", "selected", "track", "random", 91001, 0))
    for style in ORDER:
        ids.append(("transfer", "amp", style, "climb", 91002, 0))
    for path in ("climb", "random", "stop"):
        ids.append(("stress", "selected", "track", path, 91002, 0))
    failure = next(
        (
            r
            for r in rows
            if r["group"] == "stress"
            and r["path"] == "stop"
            and r["model"] == "selected"
            and not r["complete"]
            and r["valid"] > 10
        ),
        None,
    )
    if failure:
        example = ("stress", "selected", "track", "stop", failure["seed"], failure["episode"])
        if example not in ids:
            ids.append(example)
    files = []
    for i, (group, model, style, path, seed, ep) in enumerate(ids):
        (row,) = [
            r
            for r in rows
            if (r["group"], r["model"], r["style"], r["path"], r["seed"], r["episode"])
            == (group, model, style, path, seed, ep)
            and r["count"] in (0, 20)
        ]
        actor, extra = benchmark.models(args.models, style, model, benchmark.SELECTED)
        data = scenes.batch(
            style,
            seed,
            1,
            (row["planned"] - 1) / 50,
            offset=ep,
            loops=args.models / "loops.npz",
            stress=row["stress"],
            path=path,
            count=row["count"],
            speed=row["speed"],
        )
        out = args.out / "flights" / f"{i + 1:02d}"
        label = {
            "styles": "常规",
            "pillars": "20 柱",
            "transfer": "高度变化 · 2×",
            "stress": "压力测试",
        }[group]
        label += f" · {path} · " + ("AMP" if extra else actor.parent.name)
        current = evaluate.simulate(
            data, style, seed, ep, actor, extra, save=[ep], out=out, label=label
        )[0]
        if (current["complete"], current["passed"]) != (row["complete"], row["passed"]):
            raise ValueError(f"replay disagrees with benchmark for {label} {seed}/{ep}")
        file = out / f"{style}-{seed}-{ep}.npz"
        files.append(file)
        n, error = infer.check(file, args.models)
        print(file, n, error, flush=True)
    viewer.build(files, args.out / "flight.html")
    if args.preview:
        # Start ffmpeg from a process with no active JAX threads.
        sys.stdout.flush()
        os.execv(
            sys.executable,
            [
                sys.executable,
                "-m",
                "cinema.preview",
                *map(str, files[:5]),
                "--seconds",
                "3",
                "3",
                "4.4",
                "7.6",
                "3",
                "--out",
                str(args.out / "flight.gif"),
                "--mp4",
                str(args.out / "flight.mp4"),
            ],
        )


if __name__ == "__main__":
    main()
