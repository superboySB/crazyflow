"""Score a fixed flight at several deadlines without changing or resimulating its decisions."""

import argparse
import json
from pathlib import Path

import numpy as np

from aer.task import HZ

TICKS = (170, 180, 190, 200, 210, 220, 230, 240)


def score(outcome: np.ndarray, length: np.ndarray, horizon: int) -> list[dict]:
    """Keep all trajectories that terminated before each deadline, censor later events."""
    n = len(length)
    if (
        horizon < max(TICKS)
        or n < 2
        or n % 2
        or outcome.shape != (n,)
        or length.shape != (n,)
        or not np.isin(outcome, list("SCFT")).all()
        or not ((length >= 1) & (length <= horizon)).all()
        or (length[outcome == "T"] != horizon).any()
    ):
        raise ValueError("Expected complete paired evaluations of at least 12 seconds")
    rows = []
    for tick in TICKS:
        result = np.where(length <= tick, outcome, "T")
        success = result == "S"
        rows.append(
            dict(
                seconds=tick / HZ,
                success=int(success.sum()),
                both=int(success.reshape(-1, 2).all(1).sum()),
                collision=int((result == "C").sum()),
                false_stop=int((result == "F").sum()),
                timeout=int((result == "T").sum()),
                mean_success_s=float(length[success].mean() / HZ) if success.any() else None,
            )
        )
    return rows


def summarize(path: Path) -> dict:
    """Read only small event arrays from the original evaluation archive."""
    meta = json.loads(path.with_suffix(".json").read_text())
    with np.load(path, allow_pickle=False) as log:
        outcome, length = log["outcome"], log["length"]
    if len(length) != meta["n"] or any(
        int((outcome == code).sum()) != meta[name]
        for code, name in zip(
            "SCFT", ("success", "collision", "false_stop", "timeout"), strict=True
        )
    ):
        raise ValueError(f"Scorecard does not match the flight archive at {path}")
    keys = ("sha256", "step", "layout", "mode", "split", "n", "steps")
    return dict(
        index=meta.get("index", 0),
        **{k: meta[k] for k in keys if k in meta},
        curve=score(outcome, length, meta.get("steps", 0)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("flights", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(
        json.dumps([summarize(f) for f in args.flights], indent=2, allow_nan=False) + "\n"
    )
