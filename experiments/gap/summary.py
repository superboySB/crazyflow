"""Summarize paired deltas across training seeds without treating repeated scenes as independent."""

import json
import sys
from pathlib import Path
from statistics import mean, stdev


def summarize(rows: list[dict]) -> None:
    """Validate the paired counts and print one row per auxiliary weight."""
    controls = {r["seed"]: r for r in rows if r["weight"] == 0}
    if not controls or len({(r["seed"], r["weight"]) for r in rows}) != len(rows):
        raise ValueError("Missing control or duplicate run")
    for weight in sorted({r["weight"] for r in rows}):
        arm = [r for r in rows if r["weight"] == weight]
        if {r["seed"] for r in arm} != set(controls):
            raise ValueError("Missing paired run")
        deltas = []
        for row in arm:
            ref = controls[row["seed"]]
            delta = row["wins"] - row["losses"]
            if row["n"] != ref["n"] or row["successes"] - ref["successes"] != delta:
                raise ValueError("Inconsistent paired counts")
            deltas.append(100 * delta / row["n"])
        if "hold" in arm[0]:
            margins = [
                r["median_clearance_mm"] for r in arm if r["median_clearance_mm"] is not None
            ]
            extra = dict(
                hold=arm[0]["hold"],
                overlap_pct=mean(100 * r["wall_overlap"] / r["n"] for r in arm),
                mean_median_clearance_mm=mean(margins) if margins else None,
            )
        else:
            extra = {
                key: mean(r[key] for r in arm)
                for key in ("rmse_mm", "r2", "excitation", "prediction_over_copy")
            }
        print(
            json.dumps(
                dict(
                    weight=weight,
                    seeds=len(arm),
                    success_pct=mean(100 * r["successes"] / r["n"] for r in arm),
                    delta_pp=mean(deltas),
                    sd_delta_pp=stdev(deltas) if len(deltas) > 1 else None,
                    **extra,
                )
            )
        )


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("paired.json")
    raw = json.loads(path.read_text())
    if isinstance(raw, dict):
        for hold in (False, True):
            summarize([r for r in raw["rows"] if r["hold"] == hold])
    else:
        summarize(raw)
