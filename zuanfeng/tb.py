"""Write scalar TensorBoard events directly on the host CPU of a JAX process.

No TensorFlow, PyTorch, worker thread or accelerator context is needed. The wire
format is the scalar subset of Event/Summary protobufs in a TFRecord stream.
The legacy training image already includes google-crc32c. Tests read these files
through TensorBoard's official EventAccumulator.
"""

import argparse
import hashlib
import json
import math
import struct
import time
from pathlib import Path
from typing import Any

import google_crc32c

_UPDATE_NAMES = {
    "bptt": ("objective", "gradient_norm"),
    "ppo": ("actor_loss", "critic_loss", "mean_reward"),
    "supertrack": ("actor_loss", "world_model_loss", "critic_loss"),
    "supermimic": ("actor_loss", "world_model_loss", "critic_loss"),
}
_EVENT_FILE = "events.out.tfevents.0000000000.zuanfeng"


def _varint(n: int) -> bytes:
    """Encode the nonnegative integer used in step and protobuf length fields."""
    if n < 0:
        raise ValueError("step must be nonnegative")
    buf = bytearray()
    while n >= 128:
        buf.append((n & 127) | 128)
        n >>= 7
    buf.append(n)
    return bytes(buf)


def _field(tag: int, data: bytes) -> bytes:
    return bytes([(tag << 3) | 2]) + _varint(len(data)) + data


def _crc(data: bytes) -> bytes:
    crc = google_crc32c.value(data)
    masked = ((crc >> 15) | (crc << 17)) + 0xA282EAD8
    return struct.pack("<I", masked & 0xFFFFFFFF)


def _frame(data: bytes) -> bytes:
    size = struct.pack("<Q", len(data))
    return size + _crc(size) + data + _crc(data)


def _event(step: int, wall_time: float, values: dict[str, float]) -> bytes:
    # Summary.Value fields 1 and 2 are tag and simple_value. Event fields 1,
    # 2, 3 and 5 are wall_time, step, file_version and summary.
    summary = b"".join(
        _field(1, _field(1, tag.encode()) + b"\x15" + struct.pack("<f", value))
        for tag, value in values.items()
    )
    prefix = b"\x09" + struct.pack("<d", wall_time) + b"\x10" + _varint(step)
    return _frame(prefix + _field(5, summary))


def _scalars(record: dict[str, Any], config: dict[str, Any]) -> dict[str, float]:
    result = {}

    def collect(tag: str, value: Any) -> None:
        if isinstance(value, dict):
            for part, number in value.items():
                collect(f"{tag}/{part}", number)
        elif isinstance(value, (int, float)) and math.isfinite(value):
            result[tag] = float(value)

    for name, value in record.items():
        if name == "step":
            continue
        if name == "update":
            if isinstance(value, list):
                labels = config.get("update_names", _UPDATE_NAMES.get(config.get("method"), ()))
                value = {
                    labels[i] if i < len(labels) else f"metric_{i}": v for i, v in enumerate(value)
                }
            collect("train", value)
        elif name in {"seconds", "samples"}:
            collect(f"progress/{name}", value)
        elif name in {"train", "validation", "eval"} or "/" in name:
            collect(name, value)
        else:
            collect(f"validation/{name}", value)
    return result


def _header(t: float) -> bytes:
    return _frame(b"\x09" + struct.pack("<d", t) + _field(3, b"brain.Event:2"))


def log_record(out: str | Path, record: dict[str, Any], config: dict[str, Any]) -> None:
    """Append one JSON-compatible training record and immediately expose it to readers."""
    path = Path(out) / "tensorboard" / _EVENT_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    now = time.time()
    data = _event(int(record["step"]), now, _scalars(record, config))
    with path.open("ab") as f:
        if f.tell() == 0:
            f.write(_header(now))
        f.write(data)


def _runs(source: Path) -> dict[str, dict[str, Any]]:
    """Read one training archive or discover finished JSON lines in a training tree."""
    if source.is_file() and source.name != "curve.jsonl":
        return json.loads(source.read_text())
    if source.is_file():
        source = source.parent
    runs = {}
    for path in sorted(source.rglob("curve.jsonl")):
        directory = path.parent
        name = str(directory.relative_to(source)) if source != directory else source.name
        # A concurrently running process may still be writing its final line.
        lines = path.read_text().splitlines(keepends=True)
        records = []
        for line in lines:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                if line.endswith("\n"):
                    raise
        if records:
            runs[name] = {
                "curve": records,
                "config": json.loads((directory / "config.json").read_text()),
                "directory": directory,
            }
    if not runs:
        raise ValueError(f"No training curves under {source}")
    return runs


def export(sources: list[Path], output: Path, evaluation: Path | None = None) -> int:
    """Rebuild events for archived runs, with optional final evaluations keyed by name."""
    runs = {}
    for source in sources:
        new = _runs(source)
        duplicate = runs.keys() & new.keys()
        if duplicate:
            raise ValueError(f"Duplicate run names: {sorted(duplicate)}")
        runs.update(new)
    extra = {}
    if evaluation:
        for row in json.loads(evaluation.read_text()):
            name = row["name"]
            if name not in runs:
                continue
            run = runs[name]
            digest = row.get("sha256")
            if "directory" in run:
                if not digest:
                    raise ValueError(f"Missing checkpoint hash for {name}")
                directory = run["directory"]
                for variant in ("last", "best"):
                    checkpoint = directory / f"{variant}.npz"
                    if (
                        checkpoint.exists()
                        and hashlib.sha256(checkpoint.read_bytes()).hexdigest() == digest
                    ):
                        run["step"] = (
                            json.loads((directory / "best.json").read_text())["step"]
                            if variant == "best"
                            else run["curve"][-1]["step"]
                        )
                        run["sha256"] = digest
                        break
            if run.get("sha256") != digest:
                raise ValueError(f"Mismatched checkpoint hash for {name}")
            for metric in (
                "success_rate",
                "margin_p05_mm",
                "short_mae_mm",
                "wide_mae_mm",
                "tilt_mae_deg",
                "vx_mps",
            ):
                if row.get(metric) is not None:
                    extra.setdefault(name, {})[f"test/{row['suite']}/{metric}"] = row[metric]
        if not extra:
            raise ValueError("No evaluation rows matched the exported run names.")
    for name, run in runs.items():
        if not name or Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(f"Invalid run name {name}")
        records = run["curve"]
        selected = run.get("step", records[-1]["step"])
        if name in extra and selected not in {r["step"] for r in records}:
            raise ValueError(f"Selected evaluation step is missing in {name}")
        start = time.time() - records[-1].get("seconds", 0)
        directory = output / name
        directory.mkdir(parents=True, exist_ok=True)
        tmp = directory / ".zuanfeng-tb.tmp"
        previous = -1
        with tmp.open("wb") as f:
            f.write(_header(start))
            for row in records:
                step = int(row["step"])
                if step <= previous:
                    raise ValueError(f"Unordered steps in {name}")
                previous = step
                data = _scalars(row, run["config"])
                if step == selected:
                    data.update(extra.get(name, {}))
                f.write(_event(step, start + row.get("seconds", 0), data))
        tmp.replace(directory / _EVENT_FILE)
    return len(runs)


def main() -> None:
    """Convert training archives or raw experiment folders into TensorBoard runs."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/tensorboard"))
    parser.add_argument("--evaluation", type=Path, help="optional compare summary.json")
    args = parser.parse_args()
    count = export(args.sources, args.output, args.evaluation)
    print(f"Wrote {count} TensorBoard runs to {args.output}")


if __name__ == "__main__":
    main()
