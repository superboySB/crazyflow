"""Evaluate learned STOP away from exact endpoint duplicates on validation demonstrations."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scale_nav.data import load_episodes
from scale_nav.full_dataset import digest, load_dict
from scale_nav.image_goal import make_model
from scripts.calibrate_image_stop import labels
from scripts.summarize_image_goal import NAMES


@torch.inference_mode()
def probe(model, pairs, near):
    # Use the deployed pairwise encoder. The stop head has no action input.
    image = torch.cat(pairs)
    goal = torch.cat([x[-1:].expand_as(x) for x in pairs])
    probability = (
        torch.cat(
            [
                model.act(x, g, torch.zeros((len(x), 3), device=x.device))[1].sigmoid()
                for x, g in zip(image.split(256), goal.split(256), strict=True)
            ]
        )
        .cpu()
        .numpy()
    )
    endpoint = np.zeros(len(image), dtype=bool)
    endpoint[np.cumsum([len(x) for x in pairs]) - 1] = True
    if not near[endpoint].all() or not np.isfinite(probability).all():
        raise ValueError("Invalid validation stop data")

    def group(mask):
        scores = probability[mask]
        return {
            "n": len(scores),
            "stops": int((scores >= 0.5).sum()),
            "mean_probability": float(scores.mean()),
        }

    return {"endpoint": group(endpoint), "near_other": group(near & ~endpoint), "far": group(~near)}


def run(source, root, runs, device):
    folder = root / "features" / "simulation"
    index = json.loads((folder / "manifest.json").read_bytes())
    fingerprint = digest(folder / "manifest.json")
    episodes = load_episodes(source, split="val")
    near = np.concatenate([labels(ep) for ep in episodes])
    features = {v: [] for v in ("resnet", "siglip", "dinov2")}
    rows = index["rows"]
    cursor = 0
    val = []
    for i, count in enumerate(index["blocks"]):
        block = rows[cursor : cursor + count]
        cursor += count
        selected = [r for r in block if r["split"] == "val"]
        if not selected:
            continue
        blob = torch.load(
            folder / f"batch-{i:04d}.pt", map_location="cpu", mmap=True, weights_only=True
        )
        if blob["fingerprint"] != fingerprint or blob["first"] != block[0]["start"]:
            raise ValueError("Mismatched feature cache")
        for row in selected:
            val.append((row["key"], row["group"], row["frames"]))
            start = row["start"] - blob["first"]
            for v, parts in features.items():
                parts.append(blob[v][start : start + row["frames"]].to(device))
    if len(val) != 140 or val != [(e.episode_id, e.scene_id, len(e.positions)) for e in episodes]:
        raise ValueError("Validation mismatch")
    report = {}
    for tag in NAMES:
        path = runs / tag / "best.pt"
        sha = digest(path)
        if sha != json.loads((path.parent / "selected.json").read_bytes())["sha256"]:
            raise ValueError("Unexpected checkpoint")
        checkpoint = load_dict(path)
        v = checkpoint["variant"]
        if tag != f"{v}-{checkpoint['seed']}":
            raise ValueError("Checkpoint name mismatch")
        model = make_model(v, checkpoint["seed"])
        model.load_state_dict(checkpoint["model"])
        report[tag] = {"sha256": sha, **probe(model.eval().to(device), features[v], near)}
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "root", "runs"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = p.parse_args()
    report = run(args.source, args.root, args.runs, args.device)
    (args.runs / "validation_stop.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(report))
