"""Audit whether each predicted latent transition depends on its requested action."""

import argparse
import json
from pathlib import Path

import torch

from scale_nav.tof_foundation import motions
from scripts.probe_tof_rooms import policy
from scripts.summarize_tof_transition import digest
from scripts.train_tof_foundation import track


@torch.inference_mode()
def diagnose(root):
    cache = root / "probe-data"
    info = json.loads((cache / "metadata.json").read_text())
    source = root / "frozen" / "jepa.pt"
    saved = torch.load(source, map_location="cpu", weights_only=True)
    cfg = saved["config"]
    if info["names"] != cfg["dev"]["names"] or set(info["names"]) & set(cfg["train"]["names"]):
        raise ValueError("Use separate development flights for the action probe")
    net = policy(source, "cuda")
    data = torch.load(cache / "part-000.pt", map_location="cuda", weights_only=True)
    events = []
    for idx in torch.arange(info["samples"], device="cuda").split(1024):
        point = data["point"][idx]
        previous = data["previous"][idx].repeat_interleave(11, 0)
        actions = motions(track(point)).flatten(0, 1)
        z = net.encode(data["ranges"][idx].float() * 0.02).repeat_interleave(11, 0)
        future = net.encode(data["future"][idx].flatten(0, 1).float() * 0.02)
        valid = data["clearance"][idx, :, 0] > 0
        predicted = net.predict(z, actions, previous).view(len(idx), 11, 96)
        no_action = net.predict(z, torch.zeros_like(actions), previous).view_as(predicted)
        measured = (future - z).view_as(predicted)
        versions = (predicted, predicted.roll(5, dims=1), no_action, torch.zeros_like(predicted))
        errors = [(version - measured).square().mean(-1) for version in versions]
        events.append(torch.stack(errors, dim=-1)[valid])
    result = torch.cat(events)
    if len(result) != 11 * info["samples"] - info["invalid"]:
        raise ValueError("Misaligned action and future observations")
    return {
        "data": info,
        "sha256": digest(source),
        "valid": len(result),
        "mse": dict(
            zip(("command", "shift", "zero", "copy"), result.double().mean(0).tolist(), strict=True)
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    root = parser.parse_args().root
    metrics = diagnose(root)
    (root / "probe.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    print(metrics)
