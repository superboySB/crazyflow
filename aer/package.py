"""Freeze this run's final policies and training provenance without using published files."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch

from aer.pilot import _load

STAGES = (("initial", 24000, 0.00035), ("tuned", 12000, 0.00012), ("exit", 6000, 0.00008))
POLICIES = {"jepa": "fork", "bc": "fork_bc"}


def sha(path: Path) -> str:
    """Read files in chunks, including the large episode archives."""
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def lineage(root: Path, policy: str, seed: int) -> list[dict]:
    """Check the actual three-stage dependency chain, including validation checkpoint choice."""
    chain = []
    suffix = ("-bc" if policy == "bc" else "") + (f"-s{seed}" if seed else "")
    parent = None
    for stage, steps, lr in STAGES:
        folder = root / (stage + suffix)
        name = "final.pt" if stage == "exit" else "best.pt"
        path = folder / name
        record = torch.load(path, map_location="cpu", weights_only=True)
        cfg = json.loads((folder / "config.json").read_text())
        extra = "double" if stage == "initial" else "routes"
        recovery = ["paired/loft", "exitbank"] if stage == "exit" else []
        expected = dict(
            mode=POLICIES[policy],
            seed=seed,
            steps=steps,
            variant="tiny",
            batch=192,
            frames=3,
            lr=lr,
            aux=0.18,
            fork_weight=0.16,
            augment=0.85,
            visual_forks=0,
            stop_margin=1 if stage == "initial" else 0.78,
            every=1000,
            eager=False,
            data=str(root / "reach"),
            extra_data=str(root / extra),
            recovery=[str(root / f) for f in recovery],
            text=str(root / "prompts.pt"),
            init=parent,
            out=str(folder),
        )
        if record["config"] != cfg or any(cfg[k] != v for k, v in expected.items()):
            raise ValueError(f"Unexpected training recipe: {folder}")
        log = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
        if [r["step"] for r in log] != [1, 50, *range(1000, steps + 1, 1000)]:
            raise ValueError(f"Incomplete training log: {folder}")
        pick = log[-1] if name == "final.pt" else min(log, key=lambda r: r["score"])
        if (record["step"], record["score"]) != (pick["step"], pick["score"]):
            raise ValueError(f"Checkpoint and validation metrics disagree: {folder}")
        chain.append(
            dict(
                checkpoint=str(path.relative_to(root)),
                sha256=sha(path),
                step=record["step"],
                validation=record["score"],
                trajectories=cfg["trajectories"],
                inputs=["reach", extra, *recovery],
                init=chain[-1]["sha256"] if chain else None,
            )
        )
        parent = str(path)
    return chain


def freeze(root: Path) -> None:
    """Publish atomically after checking training logs, prompt centering and all six policies."""
    source = root / "prompts.pt"
    audit = root / "bench" / "audit.json"
    manifest = dict(prompts=sha(source), audit=sha(audit), weights={}, chains={})
    for tag in POLICIES:
        manifest["weights"][tag] = []
        for seed in range(3):
            chain = lineage(root, tag, seed)
            checkpoint = root / chain[-1]["checkpoint"]
            _load(checkpoint, source)
            manifest["weights"][tag].append(chain[-1]["sha256"])
            manifest["chains"][f"{tag}-s{seed}"] = chain
    out = root / "package"
    if out.exists():
        raise FileExistsError(f"Choose a new run or verify the existing package: {out}")
    pending = root / ".packaging"
    pending.mkdir()
    try:
        shutil.copyfile(source, pending / "prompts.pt")
        shutil.copyfile(audit, pending / "audit.json")
        for model, chain in manifest["chains"].items():
            shutil.copyfile(root / chain[-1]["checkpoint"], pending / f"{model}.pt")
        (pending / "manifest.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n"
        )
        verify(pending)
        pending.rename(out)
    finally:
        if pending.exists():
            shutil.rmtree(pending)


def verify(assets: Path) -> dict:
    """Reject mixed runs before reading any weights."""
    manifest = json.loads((assets / "manifest.json").read_text())
    files = {"prompts.pt": manifest["prompts"], "audit.json": manifest["audit"]}
    for tag in POLICIES:
        for seed in range(3):
            key = f"{tag}-s{seed}"
            files[key + ".pt"] = manifest["weights"][tag][seed]
            if manifest["chains"][key][-1]["sha256"] != files[key + ".pt"]:
                raise ValueError(f"Inconsistent training chain: {key}")
    for name, expected in files.items():
        if sha(assets / name) != expected:
            raise ValueError(f"Checksum mismatch: {assets / name}")
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--root", type=Path, help="Completed training directory")
    group.add_argument("--verify", type=Path, help="Existing package directory")
    a = p.parse_args()
    if a.root is not None:
        freeze(a.root)
    else:
        verify(a.verify)
    print("Verified six checkpoints, room audit and prompt table")
