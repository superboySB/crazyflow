"""Ship one validation-selected policy without training-only layers or test data."""

import argparse
import json
from pathlib import Path

import torch

from scale_nav.full_dataset import digest, load_dict
from scale_nav.metric_transition import MetricTransition, load_policy
from scripts.train_student import write_json


def picks(root):
    selected = []
    for seed in range(3):
        folder = root / f"wp-{seed}"
        choice = json.loads((folder / "selected.json").read_bytes())
        epochs = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
        best = min(epochs, key=lambda e: e["val"]["selection"])
        if (
            choice["seed"] != seed
            or best["epoch"] != choice["epoch"]
            or abs(best["val"]["selection"] - choice["val"]["selection"]) > 1.0e-5
            or digest(folder / "best.pt") != choice["sha256"]
        ):
            raise ValueError("Invalid validation selection")
        selected.append(choice)
    return sorted(selected, key=lambda x: x["val"]["selection"])


@torch.inference_mode()
def export(root, output, choice):
    seed = choice["seed"]
    ck = load_dict(root / f"wp-{seed}" / "best.pt")
    if (
        ck["kind"] not in ("metric_jepa", "metric_bc")
        or ck["seed"] != seed
        or ck["epoch"] != choice["epoch"]
    ):
        raise ValueError("Expected a selected metric checkpoint")
    net = MetricTransition(
        seed,
        dual=ck["dual"],
        compass=ck["compass"],
        centered=ck.get("centered", False),
        columns=ck.get("columns", False),
    ).eval()
    net.load_state_dict(ck["model"])
    torch.manual_seed(231)
    x = torch.randn(32, 17, 1536 if ck["dual"] else 768)
    command = torch.randn(32, 768)
    cues = torch.randn(32, 1, 3)

    def infer(policy):
        z = policy.encode(x)
        return policy.decode(z[:, None], command, cues, torch.randn(32, 1, 3))[:2]

    expected = infer(net)
    out = output / f"wp-{seed}"
    out.mkdir(exist_ok=True, parents=True)
    data = {k: ck[k] for k in ("kind", "dual", "compass", "seed", "epoch", "text_fit")}
    for name in ("columns", "siglip_text"):
        if name in ck:
            data[name] = ck[name]
    data.update(
        centered=ck.get("centered", False),
        inference_only=True,
        model=net.inference_only().state_dict(),
        training_sha256=choice["sha256"],
    )
    torch.save(data, out / "best.part")
    replica = load_policy(load_dict(out / "best.part"))
    for a, b in zip(expected, infer(replica), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    (out / "best.part").replace(out / "best.pt")
    info = {
        "epoch": choice["epoch"],
        "seed": seed,
        "training_sha256": choice["sha256"],
        "sha256": digest(out / "best.pt"),
        "weights": sum(p.numel() for p in replica.parameters()),
        "val_selection_m": choice["val"]["selection"],
    }
    write_json(out / "selected.json", info)
    print(info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoints", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--all", action="store_true", help="Include all three independently selected models"
    )
    args = p.parse_args()
    ranked = picks(args.checkpoints)
    for choice in ranked if args.all else ranked[:1]:
        export(args.checkpoints, args.output, choice)
