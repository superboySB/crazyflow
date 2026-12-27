"""Read unmodified exp3_landing_mc outputs. Pair trials by offset and seed."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def schedule():
    for value in ("1.0", "1.6", "2.25"):
        yield "tune", 1.0, "synthetic", value, 300, 12, "tune-" + value
    for wind in (0.6, 1.2):
        for model in ("base", "const", "learned", "control", "fixedfast", "high"):
            yield "test", wind, "synthetic", model, 100, 24, f"{model}-{wind}-synthetic"
    for model in ("base", "const", "learned", "control", "fixedfast", "high"):
        yield "render", 1.0, "render", model, 220, 8, model + "-1.0-render"


def collect(root):
    offsets = {}
    for split, wind, vision, gain, seed, n, stem in schedule():
        data = json.loads((root / (stem + ".json")).read_text())
        cfg = data["args"]
        if cfg["wind"] != wind or cfg["vision"] != vision or cfg["env"] != "industrial":
            raise ValueError(cfg)
        groups = ["proposed_rpi", "proposed"]
        if gain == "base" and wind == 0.6:
            groups = ["gnss", "baseline", "funnel"] + groups
        if set(cfg["strategies"].split(",")) != set(groups) or len(data["trials"]) != n * len(
            groups
        ):
            raise ValueError("Inconsistent strategy set")
        for strategy in groups:
            trials = sorted(
                (r for r in data["trials"] if r["strategy"] == strategy), key=lambda r: r["seed"]
            )
            if [r["seed"] for r in trials] != list(range(seed, seed + n)):
                raise ValueError("Expected every trial, including unsuccessful attempts")
            for r in trials:
                start = r["start_offset"]
                if start != offsets.setdefault(r["seed"], start):
                    raise ValueError("Unpaired starting positions")
                td = None
                if "td_err_x" in r:
                    td = 1000 * np.hypot(r["td_err_x"], r["td_err_y"])
                fail = r.get("failed_attempts", 0)
                yield dict(
                    split=split,
                    wind=wind,
                    guidance=strategy,
                    model=gain,
                    seed=r["seed"],
                    dx=start[0],
                    dy=start[1],
                    lock=int(r["locked"]),
                    first=int(r["locked"] and not fail),
                    failures=fail,
                    touchdown_mm=td,
                    seconds=r["t_end"],
                    frames=r["frames"],
                    fixes=r["fixes"],
                )


def summarize(rows):
    keys = dict.fromkeys((r["wind"], r["guidance"], r["model"]) for r in rows)
    for key in keys:
        group = [r for r in rows if (r["wind"], r["guidance"], r["model"]) == key]
        errors = [r["touchdown_mm"] for r in group if r["touchdown_mm"] is not None]
        yield dict(
            split=group[0]["split"],
            wind=key[0],
            guidance=key[1],
            model=key[2],
            n=len(group),
            locks=sum(r["lock"] for r in group),
            first=sum(r["first"] for r in group),
            failures=sum(r["failures"] for r in group),
            contacts=len(errors),
            median_mm=round(float(np.median(errors)), 2) if errors else None,
            p90_mm=round(float(np.quantile(errors, 0.9)), 2) if errors else None,
            mean_seconds=round(float(np.mean([r["seconds"] for r in group])), 2),
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("outputs/runs"))
    parser.add_argument("--out", type=Path, default=Path("outputs/docking"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = list(collect(args.root))
    summary = list(summarize(rows))
    for name, values in (("landings", rows), ("summary", summary)):
        with (args.out / f"{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(values[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(values)
    for row in summary:
        print(*row.values())


if __name__ == "__main__":
    main()
