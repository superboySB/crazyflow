"""Cache frozen image features for the 3DGS perturbations or SigLIP command embeddings."""

import argparse
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from scale_nav.data import load_benchmark, load_episodes
from scale_nav.visual_features import FrozenVision
from scripts.cache_full_text import save
from scripts.cache_language import encode
from scripts.cache_reflected_text import reflect
from scripts.cache_vla_text import clean
from scripts.render_recovery import COUNT, SEED


def encode_commands(values, models, path):
    values = values | {reflect(v) for v in values}
    if not values:
        raise ValueError("Empty instruction file")
    enc = encode(sorted({clean(t) for t in values}), models / "siglip-base-patch16-224", "cuda", 64)
    save({s: enc[clean(s)] for s in sorted(values)}, path)


def text_cache(source, models, out):
    for name, values in [
        (
            "train",
            {
                e.instruction
                for v in ("diverse", "goto")
                for e in load_episodes(source, instructions=v)
            },
        ),
        ("eval", {e["instruction"] for e in load_benchmark(source)["episodes"]}),
    ]:
        encode_commands(values, models, out / (name + "-siglip.pt"))


@torch.inference_mode()
def images(source, models, root, out, shard, shards):
    expected = defaultdict(list)
    for i, e in enumerate(load_episodes(source)):
        expected[e.scene_id].append(i)
    towers = [FrozenVision(k, models).cuda() for k in ("siglip", "dinov2")]
    start = time.monotonic()
    pending = set(sorted(expected)[shard::shards])
    while pending:
        available = [s for s in sorted(pending) if (root / "rgb" / (s + ".npz")).exists()]
        if not available:
            if time.monotonic() - start > 1800:
                raise TimeoutError(f"Missing {len(pending)} prompt renders")
            time.sleep(2)
            continue
        for scene in available:
            target = out / (scene + ".pt")
            pending.remove(scene)
            if target.exists():
                continue
            with np.load(root / "rgb" / (scene + ".npz")) as data:
                if data["ids"].tolist() != expected[scene] or int(data["seed"]) != SEED:
                    raise ValueError("Stale perturbation cache")
                images = torch.from_numpy(data["rgb"]).permute(0, 3, 1, 2).cuda()
                labels = torch.from_numpy(data["targets"]).view(-1, COUNT, 3)
            blocks = []
            for x in images.split(96):
                tokens = torch.cat([t(torch.cat([x, x.flip(-1)])) for t in towers], -1)
                blocks.append(torch.stack(tokens.chunk(2)))
            y = torch.cat(blocks, 1).view(2, len(expected[scene]), COUNT, 17, 1536)
            if not torch.isfinite(y).all():
                raise ValueError(scene)
            torch.save(
                {"labels": labels, "ids": expected[scene], "features": y.cpu()},
                target.with_suffix(".part"),
            )
            target.with_suffix(".part").replace(target)
            print(scene, len(pending), "remaining", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("/nav/runs/dec20/poses"))
    p.add_argument("--models", type=Path, default=Path("/nav/models"))
    p.add_argument("--source", type=Path, default=Path("/nav/refs/ScaleNav"))
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--text", action="store_true")
    mode.add_argument("--instructions", type=Path, help="Custom UTF-8 commands, one per line")
    args = p.parse_args()
    out = args.root / "features"
    out.mkdir(exist_ok=True, parents=True)
    if not 0 <= args.shard < args.shards:
        p.error("Invalid shard index")
    if args.instructions:
        values = {
            s.strip()
            for s in args.instructions.read_text(encoding="utf-8").splitlines()
            if s.strip()
        }
        encode_commands(values, args.models, args.root / "custom-siglip.pt")
    elif args.text:
        text_cache(args.source, args.models, args.root)
    else:
        images(args.source, args.models, args.root, out, args.shard, args.shards)
