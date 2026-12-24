"""Reintegrate a saved action tape without a policy and verify the paired flight scores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from aer.physics import Flight
from aer.task import RADIUS, arrived, attitude, contact, obstruction, sample


def audit(path: Path, data: Path | None = None) -> dict:
    """Verify episode identity, contact priority, stop windows and lateral passage."""
    meta = json.loads(path.with_suffix(".json").read_text())
    n = meta["n"]
    with np.load(path, allow_pickle=False) as src:
        log = dict(src)
    room, reset, target, words = sample(n, meta["split"], layout=meta["layout"])
    for key, values in zip(
        ("scene", "initial", "goal", "instruction"), (room, reset, target, words), strict=True
    ):
        np.testing.assert_array_equal(log[key], values)
    blocked = obstruction(room, reset, target)
    np.testing.assert_array_equal(log["blocked"], blocked)
    count = int(log["length"].max())
    score = np.full(n, "T")
    pending = np.ones(n, dtype=bool)
    length = np.full(n, log["action"].shape[1])
    state = log["state"]
    if not np.isfinite(state).all() or not np.all(
        (log["length"] >= 1) & (log["length"] <= len(state[0]) - 1)
    ):
        raise ValueError("Invalid states or rollout lengths")
    np.testing.assert_array_equal(reset, state[:, 0])
    peak = 0.0
    if (
        not ((log["stop"] >= 0) & (log["stop"] <= 1)).all()
        or not (np.abs(log["action"]) <= 1).all()
    ):
        raise ValueError("Invalid command tape")
    flight = Flight(reset)
    try:
        for i in range(count):
            tick = i + 1
            measured = flight.step(attitude(log["action"][:, i]))
            peak = max(peak, float(np.abs(measured[pending] - state[pending, tick]).max()))
            hit = contact(room, flight.trace).any(axis=0)
            stop = np.zeros(n, dtype=bool)
            if tick >= 10:
                stop = (log["stop"][:, tick - 10 : tick] >= 0.5).all(axis=1)
                hover = np.logical_and.reduce(
                    [arrived(state[:, k], target) for k in range(tick - 9, tick + 1)]
                )
                score[stop & pending] = np.where(hover, "S", "F")[stop & pending]
            score[hit & pending] = "C"
            length[pending & (stop | hit)] = tick
            pending &= ~(stop | hit)
    finally:
        flight.close()
    if not np.isfinite(peak) or peak > 1e-4:
        raise ValueError(f"Trajectory disagrees with simulation by {peak}")
    np.testing.assert_array_equal(score, log["outcome"])
    np.testing.assert_array_equal(length, log["length"])
    for code, key in zip("SCFT", ("success", "collision", "false_stop", "timeout"), strict=True):
        np.testing.assert_equal(int((score == code).sum()), meta[key])
    # At the 20 Hz sample closest to the plane through the cabinet centre,
    # count full lateral clearance independently of the vertical clearance.
    k = np.argmin(abs(state[:, :, 0] - room[:, 8, None]), axis=1)
    near = state[np.arange(n), k]
    passed = blocked & (score == "S")
    lateral = abs(near[:, 1] - room[:, 9]) >= room[:, 11] + RADIUS
    in_slab = abs(near[:, 0] - room[:, 8]) <= room[:, 10]
    result = dict(
        checkpoint=meta["sha256"],
        split=meta["split"],
        layout=meta["layout"],
        episodes=n,
        replay_max_abs_error=peak,
        success=int((score == "S").sum()),
        blocked=int(blocked.sum()),
        blocked_success=int(passed.sum()),
        blocked_success_clear_at_side=int((passed & lateral & in_slab).sum()),
    )
    if data is not None:
        held = {r.tobytes() for r in room}

        def read_rooms(file: Path) -> set[bytes]:
            with np.load(file) as d:
                return {r.tobytes() for r in d["scene"]}

        files = sorted(data.glob("train-*.npz"))
        if not files:
            raise FileNotFoundError(f"Missing training data in {data}")
        train = set().union(*(read_rooms(p) for p in files))
        validation = read_rooms(data / "validation.npz")
        result.update(
            rooms=len(held),
            train_rooms=len(train),
            validation_rooms=len(validation),
            overlap_train=len(held & train),
            overlap_validation=len(held & validation),
            train_validation_intersection=len(train & validation),
        )
        if (
            train & validation
            or train & held
            or (meta["split"] != "validation" and held & validation)
        ):
            raise ValueError(f"Split overlap: {result}")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("flight", type=Path, help="NPZ exported by aer.evaluate with matching JSON")
    p.add_argument("--data", type=Path, help="Also check room overlap against these demonstrations")
    args = p.parse_args()
    print(json.dumps(audit(args.flight, args.data), indent=2))
