"""Validate TensorBoard scalars against training events and plot the closed-loop validation data."""

from __future__ import annotations

import argparse
import json
import math
from html import escape
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def read(root, partial=False):
    tb = EventAccumulator(str(root / "tensorboard"), size_guidance={"scalars": 0}).Reload()
    events = [json.loads(line) for line in (root / "events.jsonl").read_text().splitlines()]
    reference = {
        (e["tag"] + "/" + key, e["step"]): v for e in events for key, v in e["metrics"].items()
    }
    for name in tb.Tags()["scalars"]:
        for entry in tb.Scalars(name):
            original = reference.pop((name, entry.step))
            if not math.isclose(entry.value, original, abs_tol=1e-8, rel_tol=1e-6):
                raise ValueError(f"{root}: {name} at step {entry.step} differs from log")
    if reference:
        raise ValueError(f"TensorBoard events missing in {root}")
    config = json.loads((root / "config.json").read_text())
    val = [(e["step"], e["metrics"]) for e in events if e["tag"] == "validation"]
    train = [e for e in events if e["tag"] == "train"]
    planned = config["args"]["steps"]
    steps = len(train)
    if [x["step"] for x in train] != list(range(1, steps + 1)) or steps > planned:
        raise ValueError(f"Inconsistent training steps in {root}")
    expected = list(range(0, steps + 1, config["args"]["validate_every"]))
    if steps == planned and expected[-1] != steps:
        expected.append(steps)
    if [k for k, _ in val] != expected or (steps != planned and not partial):
        raise ValueError(f"Incomplete training log in {root}")
    if steps < planned:
        print(
            root.name, "stopped after", steps, "of", planned, "updates, last validation", val[-1][0]
        )
    if not all(r["count"] == len(config["validation_ids"]) for _, r in val):
        raise ValueError(f"Validation sample count changed in {root}")
    best = max(val, key=lambda point: (point[1]["success"], point[1]["spl"]))
    print(
        root.name,
        steps,
        "updates",
        sum(e["metrics"]["tokens"] for e in train),
        "trained tokens",
        sum(e["metrics"].get("episodes", 0) for e in train),
        "online episodes",
        round(events[-1]["elapsed_s"], 1),
        "seconds, best",
        best,
    )
    return config, val


def chart(runs, target, partial=None):
    colors = ("#26d6bd", "#ff956f", "#a0b2ff", "#ffd26f")
    if not 1 <= len(runs) <= len(colors):
        raise ValueError("Expected one to four curves")
    stats = {k: read(path, k == partial) for k, path in runs.items()}
    c0 = next(iter(stats.values()))[0]
    for c, _ in stats.values():
        if any(c[k] != c0[k] for k in ("tasks_sha256", "validation_ids")):
            raise ValueError("Compare only models validated on the same panel")
    steps = max(data[-1][0] for _, data in stats.values())
    scale = max(
        max(p[key] for _, data in stats.values() for _, p in data) for key in ("success", "spl")
    )
    upper = max(0.2, math.ceil(10 * scale) / 10)
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 438" role="img">',
        "<title>Validation at logged optimizer steps</title>",
        '<rect width="1160" height="438" rx="16" fill="#0b1724"/>',
        '<g font-family="system-ui,sans-serif" fill="#eff5ff">',
    ]

    def text(x, y, label, size=16, color="#b0c2d4", anchor="start", bold=False):
        svg.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{color}" font-weight="{650 if bold else 450}">{escape(str(label))}</text>'
        )

    text(35, 40, "CLOSED-LOOP VALIDATION", 20, "#ffffff", bold=True)
    text(
        36,
        66,
        f"{len(c0['validation_ids'])} tasks    /    raw TensorBoard points    /    no smoothing",
        15,
    )
    for i, (key, title) in enumerate([("success", "Success rate"), ("spl", "SPL")]):
        x0 = 77 + 575 * i
        text(x0, 116, title, 22, "#ffffff", bold=True)
        for j in range(5):
            v = upper * j / 4
            label = f"{100 * v:g}%" if i == 0 else f"{v:.3f}".rstrip("0").rstrip(".")
            y = 350 - 206 * j / 4
            text(x0 - 11, y + 5, label, 14, anchor="end")
            svg.append(f'<path d="M{x0} {y}h460" stroke="#2c4053"/>')
            tick = round(j * steps / 4)
            text(x0 + 460 * tick / steps, 377, tick, 14, anchor="middle")
        text(x0 + 230, 411, "Optimizer updates", 15, anchor="middle")
        for n, (name, (_, data)) in enumerate(stats.items()):
            color = colors[n]
            if not i:
                text(1123 - 154 * (len(stats) - n - 1), 46, name, 18, color, "end", True)
            coords = [(x0 + 460 * t / steps, 350 - 206 * m[key] / upper) for t, m in data]
            points = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
            svg.append(
                f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3"/>'
            )
            for x, y in coords:
                svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{color}"/>')
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(svg + ["</g></svg>"]) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True, metavar="LABEL=TRAIN_DIR")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--partial", help="One label whose training terminated before its budget")
    a = parser.parse_args()
    chart({k: Path(v) for k, v in (item.split("=", 1) for item in a.runs)}, a.out, a.partial)


if __name__ == "__main__":
    main()
