"""Offline sensitivity of a frozen NAV0 actor on expert validation trajectories.

Each intervention changes one input. Distances to the original expert command
measure sensitivity, not policy performance or correctness under a new goal.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scale_nav.student_model import Student
from scripts.train_student import Dataset, sha256


def pairing(rows, device):
    """Use the next different instruction in manifest order and match relative time."""
    if len({row["instruction"] for row in rows}) < 2:
        raise ValueError("Need at least two different validation instructions")
    indices, swaps, first, donors = [], [], [], {}
    for i, row in enumerate(rows):
        donor = next(d for d in rows[i + 1 :] + rows[:i] if d["instruction"] != row["instruction"])
        donors[row["key"]] = donor["key"]
        n = row["frames"]
        indices.append(row["start"] + np.arange(n))
        swaps.append(donor["start"] + np.rint(np.linspace(0, donor["frames"] - 1, n)).astype(int))
        first.append(np.arange(n) == 0)
    idx, swap, bos = (
        torch.as_tensor(np.concatenate(parts), device=device) for parts in (indices, swaps, first)
    )
    return idx, swap, bos, donors


def predict(model, rgb, text, prev):
    # Match the batch size and precision of train_student.evaluate.
    results = [
        model.act(*batch)
        for batch in zip(rgb.split(128), text.split(128), prev.split(128), strict=True)
    ]
    mean, logits = (torch.cat(parts) for parts in zip(*results, strict=True))
    return mean, logits.sigmoid()


def errors(pred, target, reference, mask, std):
    err = (pred[mask] - target[mask]).abs().mean(0)
    change = (pred[mask] - reference[mask]).abs().mean(0)
    return {
        "normalized_mae": err.mean().item(),
        "mae_m_m_rad": (err * std).tolist(),
        "normalized_mean_abs_change": change.mean().item(),
        "mean_abs_change_m_m_rad": (change * std).tolist(),
    }


@torch.no_grad()
def probe(data, language, checkpoint):
    torch.set_float32_matmul_precision("high")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = Dataset(data, language, device)
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    for name in ("mean", "std"):
        if not torch.equal(getattr(dataset, name).cpu(), torch.tensor(ckpt[name])):
            raise ValueError("Checkpoint and dataset use different action statistics")
    model = Student(ckpt["kind"])
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    idx, swap, first, donors = pairing(dataset.valid, device)
    rgb = dataset.rgb[idx]
    text = dataset.text[dataset.ids[idx]]
    prev, target = dataset.prev[idx], dataset.action[idx]
    mask = ~dataset.stop[idx]
    std = dataset.std
    zero_command = (-dataset.mean / std).expand_as(prev)
    base, stop = predict(model, rgb, text, prev)
    variants = {
        "original": (base, stop),
        "hold_previous": (prev, None),
        "swap_instruction": predict(model, rgb, dataset.text[dataset.ids[swap]], prev),
        "swap_rgb": predict(model, dataset.rgb[swap], text, prev),
        "zero_previous": predict(model, rgb, text, zero_command),
    }
    results = {}
    for name, (pred, probability) in variants.items():
        metrics = errors(pred, target, base, mask, std)
        metrics["first_step"] = errors(pred, target, base, mask & first, std)
        if probability is not None:
            metrics["stop_probability_mean_abs_change"] = (probability - stop).abs().mean().item()
        results[name] = metrics
    return {
        "protocol": "Offline validation on expert histories, not a closed-loop policy score.",
        "reference": "MAE uses original labels. Absolute changes use original model predictions.",
        "pairing": "Next distinct instruction in cyclic val order, nearest relative frame.",
        "donors": donors,
        "kind": ckpt["kind"],
        "step": ckpt["step"],
        "checkpoint_sha256": sha256(checkpoint),
        "manifest_sha256": sha256(data / "manifest.json"),
        "language_sha256": sha256(language),
        "episodes": len(dataset.valid),
        "frames": len(idx),
        "actions": int(mask.sum()),
        "first_steps": int((mask & first).sum()),
        "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "language", "checkpoint", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = probe(args.data, args.language, args.checkpoint)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result))
