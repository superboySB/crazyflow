"""Prepare separate 3DGS scene splits and the frozen SigLIP and DINOv2 caches."""

import argparse
import os
from pathlib import Path

from scale_nav.data import load_benchmark, load_episodes


def scenes(args):
    from scale_nav.assets import _fetch, _interiorgs, public_files

    args.output = args.root / "interior"
    benchmark = load_benchmark(args.source)
    evaluation = set(benchmark["assets"])
    demonstrations = {e.scene_id for e in load_episodes(args.source)}
    if len(evaluation) != 45 or len(demonstrations) != 650 or evaluation & demonstrations:
        raise ValueError("Inconsistent scene splits")
    selected = evaluation if args.split == "eval" else demonstrations
    tools = Path("/nav/cache/scene-tools")
    os.environ["PATH"] = os.pathsep.join(
        (
            str(tools / "node-v22.17.0-linux-x64/bin"),
            str(tools / "node_modules/.bin"),
            os.environ["PATH"],
        )
    )
    args.converter = "splat-transform"
    if args.split == "eval":
        # The benchmark has 45 public navmeshes and six public conversions.
        # The other 39 conversions and all labels require InteriorGS access.
        for record in public_files(benchmark, "full"):
            if Path(record[2]).name.split(".")[0] in evaluation:
                _fetch(record, args.output, args.verify_only)
    else:
        # Keep the 38 demonstration meshes separate from the 45 test meshes.
        for record in public_files(benchmark, "full"):
            name = Path(record[2])
            if name.suffix == ".navmesh" and name.stem in demonstrations:
                _fetch(record, args.root, args.verify_only)
    _interiorgs(args, benchmark, selected)


def features(args):
    from scripts.full_features import main

    if not (0 <= args.shard < args.shards and args.batch > 0 and args.workers > 0):
        raise ValueError("Check shard index, batch size and worker count")
    args.stream = "simulation"
    args.kinds = ["siglip", "dinov2"]
    args.follow = False
    for mirror in (False, True):
        args.mirror = mirror
        main(args)


def verify(args):
    import torch

    from scripts.cache_reflected_text import reflect

    if args.split == "eval":
        from scale_nav.full_dataset import load_dict

        cache = load_dict(args.text / "eval-siglip.pt")
        commands = {e["instruction"] for e in load_benchmark(args.source)["episodes"]}
        if set(cache) != commands | {reflect(k) for k in commands}:
            raise ValueError("Missing or unexpected benchmark strings")
        features = torch.stack(list(cache.values()))
        if features.shape != (len(cache), 768) or not torch.isfinite(features).all():
            raise ValueError("Invalid benchmark SigLIP cache")
        print("Verified", len(commands), "instructions and", len(cache), "cached vectors")
    else:
        from scripts.train_metric import prepare

        args.dual = True
        args.siglip_text = args.text / "train-siglip.pt"
        args.root = args.root / "full"
        data = prepare(args, device="cpu")
        if not torch.isfinite(data.phrases).all():
            raise ValueError("Non-finite language features")
        for part in data.x.split(1024):
            if not torch.isfinite(part).all():
                raise ValueError("Non-finite image features")
        print("Verified both views", tuple(data.x.shape), "windows", len(data.windows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("/nav/refs/ScaleNav"))
    parser.add_argument("--root", type=Path, default=Path("/nav/data"))
    tasks = parser.add_subparsers(dest="task", required=True)
    for name in ("scenes", "verify"):
        task = tasks.add_parser(name)
        task.add_argument("split", choices=("eval", "train"))
        if name == "scenes":
            task.add_argument("--verify-only", action="store_true")
        else:
            task.add_argument("--text", type=Path, default=Path("/nav/runs/dec20/poses"))
    visual = tasks.add_parser("features")
    visual.add_argument("--models", type=Path, default=Path("/nav/models"))
    visual.add_argument("--batch", type=int, default=96)
    visual.add_argument("--workers", type=int, default=6)
    visual.add_argument("--shard", type=int, default=0)
    visual.add_argument("--shards", type=int, default=1)
    opts = parser.parse_args()
    {"scenes": scenes, "features": features, "verify": verify}[opts.task](opts)
