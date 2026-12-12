"""Run upstream Direct on causal inputs and record a reference action batch."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from fit import dataset, network
from torch import nn


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    paths = sorted(args.folder.glob("*.npz"))
    for p in paths:
        meta = json.loads(p.with_suffix(".json").read_text())
        if meta["variant"] not in ("intact", "control", "sadl"):
            continue
        model = network().cuda().eval()
        guide = (
            nn.Sequential(
                nn.Linear(344, 128), nn.ELU(), nn.Linear(128, 128), nn.ELU(), nn.Linear(128, 344)
            )
            .cuda()
            .eval()
        )
        with np.load(p) as weights:
            for k, m in (("model", model), ("guide", guide)):
                m.load_state_dict(
                    {
                        t.removeprefix(k + "."): torch.as_tensor(weights[t])
                        for t in weights.files
                        if t.startswith(k + ".")
                    },
                    strict=True,
                )
        x, u, a, starts, offsets = dataset(
            f"outputs/teacher/{meta['teacher']}-probe.npz", 256, meta["keep"]
        )
        ids = starts[torch.linspace(0, len(starts) - 1, 1024, dtype=torch.long, device="cuda")]
        current = x[ids, None]
        prev = a[ids, None]

        def direct(g):
            return model.get_action({"pixels": current, "goal": g, "action": prev}, horizon=1)[:, 0]

        goal = guide(current)
        deploy = direct(goal)
        zero = direct(current)
        future = direct(x[ids + offsets[-1], None])
        mae = lambda v: float((v.clamp(-1, 1) - u[ids]).square().mean())
        print(p.stem, "deploy / zero / privileged future MSE", mae(deploy), mae(zero), mae(future))
        np.savez_compressed(
            args.out / p.name,
            x=current[:, 0].cpu().numpy(),
            prev=prev[:, 0].cpu().numpy(),
            deploy=deploy.cpu().numpy(),
            zero=zero.cpu().numpy(),
            target=u[ids].cpu().numpy(),
            future=future.cpu().numpy(),
        )


if __name__ == "__main__":
    main()
