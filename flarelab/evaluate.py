"""Select actors on validation routes, or test a set of selected policies alongside FLARE."""

import shutil
import time
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from torch.utils.tensorboard import SummaryWriter

from . import challenge, core


def means(raw, idx, j):
    return {k: float(v[idx, j].mean(dtype=np.float64)) for k, v in raw.items()}


def select(args, device):
    start = time.perf_counter()
    run = args.select
    cfg = core.read(run / "config.json")
    snapshots = sorted((run / "snapshots").glob("*.pt"), key=lambda f: int(f.stem))
    if len(snapshots) < 2 or int(snapshots[-1].stem) != cfg["iterations"]:
        raise ValueError("Run incomplete")
    actors = [core.actor(p, device) for p in snapshots]
    raw, _ = challenge.assess(
        actors, ["normal"], device, args.episodes, challenge.VALID, args.frames
    )
    rows = []
    with SummaryWriter(str(run / "tensorboard")) as writer:
        for i, path in enumerate(snapshots):
            step = int(path.stem)
            stats = means(raw, i, 0)
            rows.append(dict(step=step, **stats))
            for metric, value in stats.items():
                writer.add_scalar("validation/" + metric, value, step)
            print("validation", step, stats, flush=True)
    best = max(rows, key=lambda r: r["score"])
    chosen = run / "best.pt"
    shutil.copyfile(run / "snapshots" / f"{best['step']}.pt", chosen)
    core.write(
        run / "selection.json",
        dict(
            key=challenge.VALID,
            n=args.episodes,
            frames=args.frames,
            seconds=time.perf_counter() - start,
            sha256=core.digest(chosen),
            best=best,
            rows=rows,
        ),
    )
    np.savez_compressed(run / "validation.npz", **{k: v[:, 0] for k, v in raw.items()})


def evaluate(args, device):
    start = time.perf_counter()
    folders = sorted(p.parent for p in args.source.glob("*/best.pt"))
    if args.omit:
        if args.omit not in {d.name for d in folders}:
            raise ValueError(f"Unknown run to omit: {args.omit}")
        folders = [d for d in folders if d.name != args.omit]
    if not folders:
        raise ValueError("No validated policies in this folder")
    paths = [core.OFFICIAL]
    names = ["upstream"]
    for d in folders:
        cfg = core.read(d / "selection.json")
        if cfg["key"] != challenge.VALID or core.digest(d / "best.pt") != cfg["sha256"]:
            raise ValueError(f"Unverified weights {d}")
        paths.append(d / "best.pt")
        names.append(d.name)
    actors = [core.actor(p, device) for p in paths]
    modes = ["normal", "gust", "lag", "combined"]
    raw, obs = challenge.assess(
        actors, modes, device, args.episodes, challenge.TEST, args.frames
    )
    rows = []
    for i, name in enumerate(names):
        for j, scene in enumerate(modes):
            stats = means(raw, i, j)
            rows.append(dict(name=name, scene=scene, **stats))
            print(name, scene, stats, flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    core.write(
        args.output / "metrics.json",
        dict(
            key=challenge.TEST,
            episodes=args.episodes,
            steps=args.frames,
            actors=names,
            scenes=modes,
            rows=rows,
            device=device,
            weights={name: core.digest(path) for name, path in zip(names, paths)},
            seconds=time.perf_counter() - start,
        ),
    )
    np.savez_compressed(args.output / "games.npz", **raw)
    np.savez_compressed(args.output / "states.npz", **obs)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--select", type=Path)
    parser.add_argument("--source", type=Path, default=Path("release"))
    parser.add_argument("--output", type=Path, default=Path("outputs/test"))
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--omit", help="Leave out one run, for example guard-2048-s2")
    parser.add_argument("--frames", type=int, default=1500)
    args = parser.parse_args()
    if args.episodes is None:
        args.episodes = 64 if args.select else 128
    if args.episodes < 1 or not 1 <= args.frames <= 1500:
        parser.error("Positive episodes and 1 to 1500 frames required")
    if args.select:
        select(args, core.boot(challenge.VALID))
    else:
        evaluate(args, core.boot(challenge.TEST))


if __name__ == "__main__":
    main()
