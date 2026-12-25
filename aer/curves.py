"""Export all recorded training and validation scalars, then re-read every event."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.tensorboard import SummaryWriter

from aer.package import STAGES, sha

TRAIN = ("loss", "action_smooth_l1", "stop_bce", "grad_norm")
AUX = ("fork", "inverse", "tangent", "sigreg")
VALID = ("roll_mae", "pitch_mae", "yaw_mae", "thrust_mae", "stop_bce")


def export_run(root: Path, destination: Path, key: str, chain: list[dict]) -> None:
    """Join stage-local steps at offsets 0, 24000 and 36000. Never interpolate samples."""
    tags = TRAIN + (AUX if key.startswith("jepa-") else ())
    history = []
    offset = 0
    for number, (stage, (_, steps, _)) in enumerate(zip(chain, STAGES, strict=True), 1):
        checkpoint = root / stage["checkpoint"]
        if sha(checkpoint) != stage["sha256"]:
            raise ValueError(f"Changed checkpoint: {checkpoint}")
        source = checkpoint.parent / "metrics.jsonl"
        records = [json.loads(line) for line in source.read_text().splitlines()]
        if [r["step"] for r in records] != [1, 50, *range(1000, steps + 1, 1000)]:
            raise ValueError(f"Incomplete history: {source}")
        if (
            records[-1 if number == 3 else np.argmin([r["score"] for r in records])]["step"]
            != stage["step"]
        ):
            raise ValueError(f"Unexpected selection: {source}")
        for row in records:
            scalars = {"train/" + k: v for k, v in zip(tags, row["loss"], strict=True)}
            scalars.update(
                {"validation/" + k: v for k, v in zip(VALID, row["validation"], strict=True)}
            )
            scalars["validation/score"] = row["score"]
            scalars["schedule/stage"] = number
            scalars["schedule/selected"] = float(row["step"] == stage["step"])
            history.append((offset + row["step"], scalars))
        offset += steps
    with SummaryWriter(log_dir=str(destination)) as writer:
        for step, scalars in history:
            for name, value in scalars.items():
                writer.add_scalar(name, value, step)
    # Stable, portable file names without the originating host or process ID.
    [file] = destination.glob("events.out.tfevents.*")
    file.rename(destination / "events.out.tfevents.aer")
    reader = EventAccumulator(str(destination), size_guidance={"scalars": 0}).Reload()
    for name in history[0][1]:
        rows = reader.Scalars(name)
        np.testing.assert_array_equal([r.step for r in rows], [t for t, _ in history])
        np.testing.assert_allclose(
            [r.value for r in rows], [v[name] for _, v in history], rtol=1e-6
        )
    print(f"{key}: verified {len(history)} steps x {len(history[0][1])} scalars")


def export(root: Path) -> None:
    """Create an isolated TensorBoard directory tied to the verified training chain."""
    final = root / "tensorboard"
    if final.exists():
        raise FileExistsError(f"Refusing to merge TensorBoard histories: {final}")
    manifest = json.loads((root / "package" / "manifest.json").read_text())
    with tempfile.TemporaryDirectory(dir=root) as scratch:
        output = Path(scratch) / "tensorboard"
        for key, chain in manifest["chains"].items():
            export_run(root, output / key, key, chain)
        output.rename(final)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    export(parser.parse_args().root)
