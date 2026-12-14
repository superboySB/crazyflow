"""Frozen linear probe on normalized features and held-out motion alignment."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from cka_losses import linear_cka
from torch.nn import functional as F

from .train import Pilot, data


@lru_cache(maxsize=2)
def batches(task: str, split: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Cache a fixed observation batch and its approach-phase labels."""
    rows = data(Path(f"outputs/{task}-{split}/teacher.npz"), "cpu", task == "gc-rgb")
    return rows[0][:1024].clone(), rows[2][:1024, :14].flatten(0, 1).double()


@torch.no_grad()
def measure(path: Path) -> dict[str, float]:
    """Measure position error and motion alignment on held-out trajectories."""
    meta = json.loads(path.with_suffix(".json").read_text())
    task = Path(meta["args"]["train"]).parent.name.removesuffix("-train")
    net = Pilot(task == "gc-rgb").eval()
    with np.load(path) as f:
        for key, v in net.named_parameters():
            if not key.startswith(("reg.", "predictor.")):
                v.copy_(torch.from_numpy(f[key]))
    x0, y0 = batches(task, "train")
    x1, y1 = batches(task, "pilot")
    z0, z1 = (net.encode(x)[1][:, :14] for x in (x0, x1))
    m = net.intent(z1[:, :-1]).flatten(0, 1)
    dz = z1.diff(dim=1).flatten(0, 1)
    z0, z1 = (z.flatten(0, 1).double() for z in (z0, z1))
    avg = z0.mean(0)
    std = z0.std(0).clamp_min(1e-6)
    a = (z0 - avg) / std
    w = torch.linalg.solve(a.T @ a + torch.eye(a.shape[1]), a.T @ (y0 - y0.mean(0)))
    err = (z1 - avg) / std @ w + y0.mean(0) - y1
    return dict(
        mm=float(err.square().mean().sqrt() * 1000),
        cosine=float(F.cosine_similarity(m, dz, dim=1).mean()),
        cka=float(linear_cka(m, dz)),
    )


def main() -> None:
    """Write the probe metrics for all long-training checkpoints."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("flight/results"))
    p.add_argument("--out", type=Path, default=Path("outputs/probes.json"))
    a = p.parse_args()
    result = {}
    for path in sorted(a.root.glob("*-long/*.npz")):
        tag = f"{path.parent.name}/{path.stem}"
        result[tag] = measure(path)
        print(tag, result[tag])
    if not result:
        p.error("No long runs found")
    a.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
