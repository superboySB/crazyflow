"""Calibrate a visual proximity rule exclusively on ScaleNav validation demonstrations."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from scale_nav.data import load_episodes
from scale_nav.visual_features import WIDTH

PROTOCOL = "image-goal-mean-token-cosine-v1"
RADIUS_M = 0.75


def similarity(current, goal):
    """Mean of the 17 corresponding token cosines, including the global token."""
    return F.cosine_similarity(current.float(), goal.float(), dim=-1, eps=1e-8).mean(dim=-1)


def labels(ep):
    xz = ep.body_positions[:, [0, 2]].astype(np.float64)
    if not np.isfinite(xz).all():
        raise ValueError("Non-finite demonstration positions")
    return np.linalg.norm(xz - xz[-1], axis=1) <= RADIUS_M


def select_threshold(scores, positive):
    """Evaluate distinct scores as inclusive cutoffs. Break ties toward higher cutoffs."""
    scores = np.asarray(scores, dtype=np.float32)
    positive = np.asarray(positive, dtype=bool)
    if scores.ndim != 1 or positive.shape != scores.shape or not np.isfinite(scores).all():
        raise ValueError("Expected finite scores aligned to frame labels")
    pos = int(positive.sum())
    neg = len(positive) - pos
    if not (pos and neg):
        raise ValueError("Balanced accuracy requires both classes")
    order = np.argsort(-scores, kind="stable")
    ranked = scores[order]
    # Include all equal scores before counting a threshold's true and false positives.
    ends = np.flatnonzero(np.r_[ranked[:-1] != ranked[1:], True])
    tp = np.cumsum(positive[order], dtype=np.int64)[ends]
    tn = neg - (ends + 1 - tp)
    # This exact integer objective is 2 * pos * neg * balanced accuracy.
    objective = tp * neg + tn * pos
    best = int(np.argmax(objective))
    threshold = float(ranked[ends[best]])
    t, f = int(tp[best]), int(tn[best])
    return {
        "threshold": threshold,
        "candidate_count": len(ends),
        "tied_optima": int((objective == objective[best]).sum()),
        "tp": t,
        "fn": pos - t,
        "tn": f,
        "fp": neg - f,
        "sensitivity": t / pos,
        "specificity": f / neg,
        "precision": t / (t + neg - f),
        "balanced_accuracy": (t / pos + f / neg) / 2,
    }


@torch.inference_mode()
def calibrate(root, source, device):
    folder = root / "features" / "simulation"
    data = (folder / "manifest.json").read_bytes()
    fingerprint = hashlib.sha256(data).hexdigest()
    index = json.loads(data)
    rows = index["rows"]
    if index["format"] != "spatial4x4-v1" or sum(index["blocks"]) != len(rows):
        raise ValueError("Invalid simulation feature index")
    episodes = load_episodes(source, split="val")
    scenes = {ep.scene_id for ep in episodes}
    if (
        len(episodes) != 140
        or len(scenes) != 32
        or scenes & {r["group"] for r in rows if r["split"] == "train"}
    ):
        raise ValueError("Expected 140 independent validation demonstrations in 32 scenes")
    val = [r for r in rows if r["split"] == "val"]
    for ep, row in zip(episodes, val, strict=True):
        if (ep.episode_id, ep.scene_id, len(ep.positions)) != (
            row["key"],
            row["group"],
            row["frames"],
        ):
            raise ValueError("Validation frame alignment mismatch")
    scores = {name: [] for name in WIDTH}
    cursor = start = 0
    for i, count in enumerate(index["blocks"]):
        block = rows[cursor : cursor + count]
        cursor += count
        frames = sum(row["frames"] for row in block)
        if any(row["split"] == "val" for row in block):
            # Only map blocks containing validation data, then transfer just the val slices.
            blob = torch.load(
                folder / f"batch-{i:04d}.pt", map_location="cpu", weights_only=True, mmap=True
            )
            if (blob["fingerprint"], blob["first"], blob["frames"]) != (fingerprint, start, frames):
                raise ValueError(f"Misaligned feature block {i}")
            for row in block:
                if row["split"] != "val":
                    continue
                offset = row["start"] - start
                n = row["frames"]
                for name, width in WIDTH.items():
                    x = blob[name][offset : offset + n].to(device)
                    if x.shape != (n, 17, width) or x.dtype != torch.float16:
                        raise ValueError(f"Invalid features in block {i}")
                    scores[name].append(similarity(x, x[-1:]))
        for row in block:
            if row["start"] != start:
                raise ValueError("Noncontiguous simulation frame offsets")
            start += row["frames"]
    positive = np.concatenate([labels(ep) for ep in episodes])
    terminal = np.cumsum([len(ep.positions) for ep in episodes]) - 1
    if len(positive) != 5614 or not positive[terminal].all():
        raise ValueError("Incomplete validation frame set")
    variants = {}
    for name, parts in scores.items():
        score = torch.cat(parts).cpu().numpy()
        metrics = select_threshold(score, positive)
        decision = score >= metrics["threshold"]
        metrics["terminal_hits"] = int(decision[terminal].sum())
        metrics["nonterminal_near_recall"] = (metrics["tp"] - metrics["terminal_hits"]) / int(
            positive.sum() - len(terminal)
        )
        variants[name] = metrics
    return {
        "protocol": PROTOCOL,
        "split": "simulation-val",
        "feature_manifest_sha256": fingerprint,
        "episodes": len(episodes),
        "scenes": len(scenes),
        "frames": len(positive),
        "positive_frames": int(positive.sum()),
        "negative_frames": int((~positive).sum()),
        "radius_m": RADIUS_M,
        "positive_rule": "Horizontal body XZ distance to the demonstration end <= radius_m, including final frames",
        "score": "Mean FP32 cosine similarity of 17 corresponding frozen tokens with the last frame",
        "stop_rule": "score >= threshold",
        "selection": "Highest frame balanced accuracy over distinct scores, then highest threshold",
        "variants": variants,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "root", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    report = calibrate(args.root, args.source, args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".partial.json")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(args.output)
    print(json.dumps(report), flush=True)
