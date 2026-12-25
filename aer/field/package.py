"""Pick a common recipe using only validation values, strip training code and export curves."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from itertools import product
from pathlib import Path

import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.tensorboard import SummaryWriter

from aer.field.tiny import RECIPES, CameraPolicy


def sha(path: Path) -> str:
    """Return the file checksum used by the flight services."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_log(folder: Path, epochs: int) -> list[dict]:
    """Require a complete training trajectory before comparing its validation minimum."""
    rows = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
    if [(r["epoch"], r["step"]) for r in rows] != [(i, 199 * i) for i in range(1, epochs + 1)]:
        raise ValueError(f"Incomplete log in {folder}")
    if not all(math.isfinite(r["val"]["selection"]) for r in rows):
        raise ValueError("Invalid validation values")
    return rows


def curves(folder: Path, rows: list[dict]) -> None:
    """Export only final runs and read their scalars back from TensorBoard."""
    folder.mkdir(parents=True, exist_ok=True)
    old = set(folder.iterdir())
    with SummaryWriter(str(folder)) as writer:
        for r in rows:
            for phase in ("train", "val"):
                for key, v in r[phase].items():
                    if key == "mae":
                        for component, err in zip(
                            ("forward_m", "right_m", "yaw_rad"), v, strict=True
                        ):
                            writer.add_scalar("val/" + component, err, r["step"])
                    elif key not in ("frames", "episodes", "pairs"):
                        writer.add_scalar(f"{phase}/{key}", v, r["step"])
    (event,) = set(folder.iterdir()) - old
    event.replace(folder / "events.out.tfevents.field")
    parsed = EventAccumulator(str(folder)).Reload()
    for tag in ("train/loss", "val/selection"):
        observed = parsed.Scalars(tag)
        if [e.step for e in observed] != [r["step"] for r in rows] or not all(
            math.isfinite(e.value) for e in observed
        ):
            raise ValueError(f"Invalid exported curve {folder}/{tag}")


def select(runs: Path, part: str) -> None:
    """Export all three seeds for each method under one common protocol."""
    tiny = part == "tiny"
    dest = runs / "field/release"
    pairs = list(product(("tinyj", "tinyb") if tiny else ("jepa", "bc"), range(3)))
    logs = {}
    scores = {}
    for recipe, (epochs, _, _) in RECIPES.items():
        for m, s in pairs:
            tag = f"{m}{s}"
            folder = (
                runs / "field/tiny" / recipe / tag
                if tiny
                else runs / recipe / "upper" / m / f"wp-{s}"
            )
            logs[recipe, tag] = validate_log(folder, epochs)
        scores[recipe] = {
            m + str(s): min(r["val"]["selection"] for r in logs[recipe, m + str(s)])
            for m, s in pairs
        }
    means = {k: math.fsum(v.values()) / len(v) for k, v in scores.items()}
    win = min(means, key=means.get)
    info = dict(chosen=win, means=means, validation_minima=scores, checkpoints={})
    for m, s in pairs:
        tag = f"{m}{s}"
        rows = logs[win, tag]
        best = min(rows, key=lambda r: r["val"]["selection"])
        path = dest / ("tiny/" + tag + ".pt" if tiny else f"{m}/wp-{s}/best.pt")
        path.parent.mkdir(exist_ok=True, parents=True)
        if tiny:
            src = runs / "field/tiny" / win / tag / "best.pt"
            ck = torch.load(src, map_location="cpu", weights_only=True)
            net = CameraPolicy("tiny", ck["mode"])
            net.load_state_dict(ck["model"])
            if (ck["kind"], ck["seed"], ck["recipe"], ck["epoch"], ck["val"]) != (
                m,
                s,
                win,
                best["epoch"],
                best["val"],
            ):
                raise ValueError("Tiny selection mismatch")
            net.deploy()
            ck.update(weights=sum(x.numel() for x in net.parameters()), model=net.state_dict())
            torch.save(ck, path)
            replica = CameraPolicy("tiny", ck["mode"]).deploy()
            replica.load_state_dict(
                torch.load(path, map_location="cpu", weights_only=True)["model"]
            )
            size = ck["weights"]
        else:
            src = runs / win / "export" / m / f"wp-{s}"
            data = json.loads((src / "selected.json").read_bytes())
            if (data["seed"], data["epoch"]) != (s, best["epoch"]) or abs(
                data["val_selection_m"] - best["val"]["selection"]
            ) > 1e-5:
                raise ValueError("Waypoint selection mismatch")
            shutil.copyfile(src / "best.pt", path)
            if sha(path) != data["sha256"]:
                raise ValueError("Invalid waypoint weights")
            size = data["weights"]
        info["checkpoints"][tag] = dict(
            path=str(path.relative_to(dest)), epoch=best["epoch"], parameters=size, sha256=sha(path)
        )
        curves(dest / "tensorboard" / tag, rows)
    (dest / f"{part}.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    print(part, win, means)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("part", choices=("waypoint", "tiny"))
    p.add_argument("--runs", type=Path, default=Path("/nav/runs"))
    a = p.parse_args()
    select(a.runs, a.part)
