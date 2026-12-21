"""Package or restore exact frozen language vectors without bundling the instruction corpus."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def key(t):
    return hashlib.sha256(t.encode()).hexdigest()


def pack(source, target):
    data = torch.load(source, map_location="cpu", weights_only=True)
    words = sorted(data, key=key)
    target.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        target,
        keys=np.array([key(t) for t in words], dtype="S64"),
        vectors=torch.stack([data[t] for t in words]).numpy(),
    )
    print(target, len(words))


def restore(source, target, commands):
    words = sorted(commands, key=key)
    with np.load(source, allow_pickle=False) as f:
        if f["keys"].tolist() != [key(t).encode() for t in words]:
            raise ValueError(f"Instruction set does not match {source}")
        vectors = f["vectors"]
    if (
        vectors.shape != (len(words), 768)
        or vectors.dtype != np.float32
        or not np.isfinite(vectors).all()
    ):
        raise ValueError("Invalid SigLIP vectors")
    table = {t: torch.from_numpy(v.copy()) for t, v in zip(words, vectors, strict=True)}
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        old = torch.load(target, map_location="cpu", weights_only=True)
        if old.keys() != table.keys() or any(not torch.equal(old[t], table[t]) for t in old):
            raise ValueError(f"Different cache exists at {target}")
    else:
        tmp = target.with_suffix(".partial.pt")
        torch.save({k: table[k] for k in sorted(table)}, tmp)
        tmp.replace(target)
    print(target, len(table))


def main(a):
    for split in ("train", "eval"):
        table = a.cache / (split + "-siglip.pt")
        archive = a.assets / (split + ".npz")
        if a.pack:
            pack(table, archive)
            continue
        from scale_nav.data import load_benchmark, load_episodes
        from scripts.cache_reflected_text import reflect

        if split == "train":
            words = {
                e.instruction
                for v in ("diverse", "goto")
                for e in load_episodes(a.source, instructions=v)
            }
        else:
            words = {e["instruction"] for e in load_benchmark(a.source)["episodes"]}
        restore(archive, table, words | {reflect(w) for w in words})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack", action="store_true")
    p.add_argument("--cache", type=Path, default=Path("/nav/runs/dec20/poses"))
    p.add_argument("--assets", type=Path, default=ROOT / "assets/language")
    p.add_argument("--source", type=Path, default=Path("/nav/refs/ScaleNav"))
    main(p.parse_args())
