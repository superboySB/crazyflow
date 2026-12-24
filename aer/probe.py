"""Audit action-conditioned latent prediction on fixed Crazyflow validation windows.

The default protocol permutes controls within observed trajectories. With
--forks each control has its own physically simulated endpoint from the same
initial state. Compare MSE within each projection space. The RGB-only and
no-history inputs are diagnostic ablations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from aer.model import Model
from aer.render import render
from aer.task import sensors


def summarize(errors: dict[str, Tensor], mask: Tensor) -> dict:
    """Aggregate identical validation transitions with frame-weighted MSE."""
    result = {"transitions": int(mask.sum())}
    if not result["transitions"]:
        return result
    for name, data in errors.items():
        sample = data[mask]
        if not torch.isfinite(sample).all():
            raise ValueError(f"Nonfinite {name} MSE")
        result[name] = sample.double().mean().item()
    for name in ("shuffled", "copied"):
        if result[name] > 0:
            result["gain_vs_" + name] = 1 - result["matched"] / result[name]
    return result


def load_training_model(path: Path, device: str) -> tuple[Model, dict]:
    """Require the full transition predictor. A BC/export checkpoint is insufficient."""
    payload = path.read_bytes()
    ck = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
    config = ck["config"]
    net = Model(config["variant"], config["mode"])
    if net.dynamics is None:
        raise ValueError(f"No dynamics in {path}")
    net.load_state_dict(ck["model"], strict=True)
    info = {
        "variant": config["variant"],
        "mode": config["mode"],
        "seed": config["seed"],
        "step": ck["step"],
        "checkpoint_sha256": hashlib.sha256(payload).hexdigest(),
    }
    return net.eval().requires_grad_(False).to(device), info


@torch.inference_mode()
def probe(args: argparse.Namespace) -> dict:
    """Draw exactly one replayable window from each selected validation trajectory."""
    path = args.data / "validation.npz"
    with np.load(path) as data:
        scene = data["scene"]
        trajectories = data["trajectory"]
    count = min(args.limit, len(scene)) if args.limit else len(scene)
    frames = args.frames
    length = trajectories.shape[1]
    if count < 2 or args.batch < 2 or not 2 <= frames <= length:
        raise ValueError("Require two validation sequences and at least two frames per window")
    rng = np.random.default_rng(args.seed)
    indices = rng.permutation(len(scene))[:count]
    starts = rng.integers(length - frames + 1, size=count)
    sequences = trajectories[indices[:, None], starts[:, None] + np.arange(frames)]
    states = torch.as_tensor(sequences[:, :, :12])
    obs = torch.as_tensor(sensors(sequences[:, :, :12], sequences[:, :, 12:16]))
    issued = torch.as_tensor(sequences[:, :, 12:16]).roll(-1, dims=1)
    issued[:, -1].zero_()
    moving = states[:, :-1, 3:6].norm(dim=-1) >= 0.35
    masks = {"all": torch.ones_like(moving), "moving": moving, "slow": ~moving}
    groups = {"all_sensors": obs, "no_previous_action": obs.clone(), "rgb_only": obs * 0}
    groups["no_previous_action"][:, :, -4:] = 0
    report = {
        "validation_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "seed": args.seed,
        "trajectories": count,
        "frames": frames,
        "batch": args.batch,
        "moving_mps": 0.35,
        "results": [],
    }
    # Shuffle entire command windows by a cyclic half-batch shift. Merge
    # singleton tails so every negative belongs to a different trajectory.
    parts = list(torch.arange(count).split(args.batch))
    if len(parts[-1]) == 1:
        parts[-2] = torch.cat(parts[-2:])
        parts.pop()
    cameras = torch.as_tensor(scene[indices])
    images = []
    for part in parts:
        rooms = cameras[part].repeat_interleave(frames, dim=0).to(args.device)
        poses = states[part].flatten(0, 1).to(args.device)
        frames_rgb = render(rooms, poses).reshape(len(part), frames, 3, 64, 96)
        images.append(frames_rgb.cpu())
    for checkpoint in args.checkpoints:
        net, info = load_training_model(checkpoint, args.device)
        if info["mode"] == "fork":
            raise ValueError("Use --forks to validate a 0.20 s forecast")
        for key, telemetry in groups.items():
            errors = []
            for part, rgb in zip(parts, images, strict=True):
                errors.append(
                    net.transition_probe(
                        rgb.to(args.device),
                        telemetry[part].to(args.device),
                        issued[part].to(args.device),
                    )
                )
            combined = {k: torch.cat([e[k] for e in errors]).cpu() for k in errors[0]}
            info[key] = {name: summarize(combined, mask) for name, mask in masks.items()}
        report["results"].append(info)
    return report


def fork_errors(current: Tensor, target: Tensor, predicted: Tensor) -> dict[str, Tensor]:
    """Measure assignment of two real endpoint observations to two held controls.

    Average both directions before choosing the assignment. The score depends
    only on separation in the correct direction, so also report absolute MSE
    and comparison with the identity predictor.
    """
    if (
        current.shape != target[:, :1].shape
        or target.size(1) != 2
        or predicted.shape != target.shape
    ):
        raise ValueError("Expected one initial state and two branch predictions per pair")
    target = target.double()
    predicted = predicted.double()
    return {
        "matched": (predicted - target).square().mean((1, 2)),
        "flipped": (predicted.flip(1) - target).square().mean((1, 2)),
        "copied": (current.double() - target).square().mean((1, 2)),
        "target_gap": (target[:, 0] - target[:, 1]).square().mean(1),
        "predicted_gap": (predicted[:, 0] - predicted[:, 1]).square().mean(1),
    }


def fork_scores(errors: dict[str, Tensor], mask: Tensor) -> dict:
    """Count ties at half credit, retaining zero-motion or ambiguous branches."""
    vals = {k: v[mask] for k, v in errors.items()}
    result = {"pairs": int(mask.sum())}
    if not result["pairs"]:
        return result
    for key, value in vals.items():
        if not torch.isfinite(value).all():
            raise ValueError(f"Nonfinite {key} fork metric")
        result[key] = value.mean().item()
    diff = vals["flipped"] - vals["matched"]
    result["wins"] = int((diff > 0).sum())
    result["ties"] = int((diff == 0).sum())
    result["losses"] = int((diff < 0).sum())
    result["assignment_accuracy"] = (result["wins"] + 0.5 * result["ties"]) / result["pairs"]
    result["chance_accuracy"] = 0.5
    for name in ("flipped", "copied"):
        if result[name] > 0:
            result["gain_vs_" + name] = 1 - result["matched"] / result[name]
    return result


@torch.inference_mode()
def fork_probe(args: argparse.Namespace) -> dict:
    """Predict both 0.20 s endpoints without observing any intermediate frames."""
    path = args.forks
    with np.load(path) as data:
        raw = {name: data[name] for name in ("scene", "state", "previous", "action", "future")}
    total = len(raw["scene"])
    count = min(args.limit, total) if args.limit else total
    if args.batch <= 0 or count <= 0:
        raise ValueError("Require a positive batch size and a nonempty fork split")
    indices = np.random.default_rng(args.seed).permutation(total)[:count]
    if raw["scene"].ndim != 2 or raw["scene"].shape[1] not in (18, 23):
        raise ValueError("Expected one or two cabinets")
    for key, shape in (
        ("scene", (raw["scene"].shape[1],)),
        ("state", (12,)),
        ("previous", (4,)),
        ("action", (2, 4)),
        ("future", (2, 12)),
    ):
        if raw[key].shape != (total, *shape) or not np.isfinite(raw[key]).all():
            raise ValueError(f"Invalid fork field {key}")
        raw[key] = raw[key][indices].astype(np.float32, copy=False)
    if np.abs(raw["action"]).max() > 1 + 1e-5:
        raise ValueError("Expected normalized held actions in [-1,1]")
    # The initial previous command belongs to the shared history. At each ending
    # state the held command is the last one applied. Zero it at *both* times
    # in the no_previous_action ablation to rule out direct command readback.
    state = np.concatenate((raw["state"][:, None], raw["future"]), axis=1)
    previous = np.concatenate((raw["previous"][:, None], raw["action"]), axis=1)
    obs = torch.from_numpy(sensors(state, previous))
    poses = torch.from_numpy(state)
    cameras = torch.from_numpy(raw["scene"])
    actions = torch.from_numpy(raw["action"])
    moving = poses[:, 0, 3:6].norm(dim=-1) >= 0.35
    masks = {"all": torch.ones_like(moving), "moving": moving, "slow": ~moving}
    groups = {"all_sensors": obs, "no_previous_action": obs.clone(), "rgb_only": obs * 0}
    groups["no_previous_action"][:, :, -4:] = 0
    report = {
        "forks_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "pairs": count,
        "horizon_s": 0.20,
        "seed": args.seed,
        "batch": args.batch,
        "moving_mps": 0.35,
        "results": [],
    }
    parts = torch.arange(count).split(args.batch)
    images = []
    for part in parts:
        rooms = cameras[part].repeat_interleave(3, dim=0).to(args.device)
        rgb = render(rooms, poses[part].flatten(0, 1).to(args.device))
        images.append(rgb.reshape(len(part), 3, 3, 64, 96).cpu())
    for checkpoint in args.checkpoints:
        net, info = load_training_model(checkpoint, args.device)
        repeats = 1 if info["mode"] == "fork" else 4
        info["forecast_calls"] = repeats
        for key, telemetry in groups.items():
            errors = []
            for part, rgb in zip(parts, images, strict=True):
                n = len(part)
                encoded = net._encode(rgb.to(args.device), telemetry[part].to(args.device))[0]
                latent = encoded.reshape(n, 3, -1)
                current = latent[:, :1]
                command = actions[part].reshape(2 * n, 1, 4).to(args.device)
                estimate = current.repeat_interleave(2, dim=0)
                for _ in range(repeats):
                    estimate = net.dynamics.forecast(estimate, command)
                scores = fork_errors(current, latent[:, 1:], estimate.reshape(n, 2, -1))
                errors.append({k: v.cpu() for k, v in scores.items()})
            combined = {k: torch.cat([e[k] for e in errors]) for k in errors[0]}
            info[key] = {name: fork_scores(combined, mask) for name, mask in masks.items()}
        report["results"].append(info)
    return report


def main() -> None:
    """Save a machine-readable report using validation data only."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--data", type=Path, default=Path("/nav/runs/data"))
    parser.add_argument(
        "--forks", type=Path, help="Held-control validation NPZ for 0.20 s branch assignment"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--limit", type=int, default=0, help="Zero uses the full validation split")
    parser.add_argument("--frames", type=int, default=3)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--seed", type=int, default=231)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = fork_probe(args) if args.forks else probe(args)
    rendered = json.dumps(result, allow_nan=False, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
