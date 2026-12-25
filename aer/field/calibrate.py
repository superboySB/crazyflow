"""Tune a shared Tiny STOP threshold on 140 validation demonstrations only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scale_nav.data import load_episodes
from scale_nav.full_dataset import digest, load_dict
from scripts.cache_reflected_text import reflect
from torch.nn import functional as F

from aer.field.tiny import CameraPolicy

GRID = (0.25, 0.35, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98)


def stats(prob: np.ndarray, dist: np.ndarray, threshold: float) -> dict:
    """Stop on the second consecutive positive. Count missing stops as failures."""
    mask = (prob[:, 1:] >= threshold) & (prob[:, :-1] >= threshold) & np.isfinite(dist[:, 1:])
    selected = mask.argmax(axis=1) + 1
    gap = dist[np.arange(len(dist)), selected]
    ok = mask.any(1)
    return dict(
        near=int((ok & (gap <= 0.75)).sum()),
        early=int((ok & (gap > 0.75)).sum()),
        missing=int((~ok).sum()),
    )


@torch.inference_mode()
def calibrate(nav: Path, root: Path, checkpoints: Path) -> dict:
    """Replay visual references, feeding back each policy's own issued motion.

    This is a surrogate criterion. Predicted actions affect only history, never
    the held-out validation images or their distance to the reference endpoint.
    """
    rows = json.loads((nav / "data/full/pack/manifest.json").read_bytes())["episodes"]
    eps = load_episodes(nav / "refs/ScaleNav")
    text = load_dict(nav / "runs/dec20/poses/train-siglip.pt")
    val = [(r, e) for r, e in zip(rows, eps, strict=True) if r["split"] == "val"]
    if len(val) != 140 or any(
        e.split != "val" or e.episode_id != r["key"] or e.scene_id != r["scene"] for r, e in val
    ):
        raise ValueError("Invalid validation split")
    length = max(r["frames"] for r, _ in val)
    dist = np.full((len(val), length), np.inf)
    ixs = np.zeros(dist.shape, dtype=np.int64)
    for i, (r, e) in enumerate(val):
        n = r["frames"]
        p = e.body_positions[:, [0, 2]]
        dist[i, :n] = np.linalg.norm(p - p[-1], axis=1)
        ixs[i, :n] = np.arange(n) + r["start"]
        ixs[i, n:] = r["start"] + n - 1
    rgb = torch.from_numpy(np.load(root / "camera.npy", mmap_mode="r")[ixs]).cuda()
    caption = torch.stack(
        [
            text[reflect(r["instruction"]) if flip else r["instruction"]]
            for flip in (False, True)
            for r, _ in val
        ]
    )
    caption = F.normalize(caption.cuda().float(), dim=1)
    axes = torch.tensor([[1, 1, 1], [1, -1, -1]], device="cuda")[:, None, :]
    methods = {}
    digests = {}
    for name in ("tinyj", "tinyb"):
        for seed in range(3):
            key = f"{name}{seed}"
            file = checkpoints / f"{key}.pt"
            ck = load_dict(file)
            if (ck["kind"], ck["seed"]) != (name, seed):
                raise ValueError("Mismatched checkpoint")
            digests[key] = digest(file)
            net = CameraPolicy("tiny", ck["mode"]).deploy()
            net.load_state_dict(ck["model"])
            net = net.cuda()
            history = torch.zeros(len(val), 3, device="cuda")
            probs = []
            for t in range(length):
                frame = rgb[:, t]
                views = torch.cat([frame, frame.flip(-1)])[:, None]
                prior = F.pad((history * axes).reshape(-1, 1, 3), (10, 1))
                actions, logits, _ = net(views, prior, caption)
                history = (actions[:, 0, :3].view(2, -1, 3) * axes).mean(0).clamp(-1, 1)
                probs.append(logits.view(2, -1).mean(0).sigmoid())
            pred = torch.stack(probs, 1).cpu().numpy()
            if not np.isfinite(pred).all():
                raise ValueError("Invalid predictions")
            methods[key] = {t: stats(pred, dist, t) for t in GRID}
    totals = {
        t: {f: sum(m[t][f] for m in methods.values()) for f in ("near", "early", "missing")}
        for t in GRID
    }
    win = max(GRID, key=lambda t: (totals[t]["near"], -totals[t]["early"], -abs(t - 0.5)))
    return dict(
        split="val",
        episodes=len(val),
        threshold=win,
        totals=totals,
        per_policy=methods,
        sha256=digests,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("/nav/runs/field"))
    p.add_argument("--nav", type=Path, default=Path("/nav"))
    p.add_argument("--checkpoints", type=Path)
    a = p.parse_args()
    result = calibrate(a.nav, a.root, a.checkpoints or a.root / "release/tiny")
    (a.root / "calibration.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["threshold"], result["totals"])
