"""Reintegrate a saved action tape without a policy and verify the paired flight scores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from aer.physics import PHYSICS_HZ, Flight
from aer.task import HZ, RADIUS, arrived, attitude, contact, obstruction, sample


def _distribution(values: np.ndarray) -> dict:
    """Summarize per-flight minima in metres, excluding rooms with no active cabinet."""
    values = values[np.isfinite(values)]
    levels = [0, 1, 5, 50, 95]
    result = np.percentile(values, levels).tolist() if values.size else [None] * len(levels)
    return dict(
        n=int(values.size), **dict(zip(("min", "p01", "p05", "p50", "p95"), result, strict=True))
    )


class _Passages:
    """Track minimum surface gaps and full lateral passage from active integration traces."""

    def __init__(self, room: np.ndarray) -> None:
        self.room = room
        self.boxes = [room[:, j : j + 5] for j in (8, *range(18, room.shape[1], 5))]
        shape = len(self.boxes), len(room)
        self.walls = np.full(len(room), np.inf)
        self.cabinets = np.full(shape, np.inf)
        self.left = np.ones(shape, bool)
        self.right = np.ones(shape, bool)
        self.first = np.full(shape, np.inf)
        self.last = np.full(shape, -np.inf)
        self.started_before = np.zeros(shape, bool)
        self.ended_after = np.zeros(shape, bool)
        self.elapsed = 0

    def update(self, trace: np.ndarray, active: np.ndarray) -> None:
        """Include reset and the terminating tick. Discard all subsequent padding."""
        x, y, z = trace.transpose(2, 0, 1)
        wall = np.minimum(x + 1, self.room[:, 0] - x)
        wall = np.minimum(wall, self.room[:, 1] - np.abs(y))
        wall = np.minimum(wall, np.minimum(z, self.room[:, 2] - z))
        np.minimum(self.walls, wall.min(0) - RADIUS, out=self.walls, where=active)
        ticks = self.elapsed + np.arange(len(trace))[:, None]
        for j, box in enumerate(self.boxes):
            bx, by, hx, hy, height = box.T
            enabled = active & (height > 0)
            if self.elapsed == 0:
                self.started_before[j] = x[0] < bx - hx - RADIUS
            self.ended_after[j, enabled] = (x[-1] > bx + hx + RADIUS)[enabled]
            dx = np.maximum(np.abs(x - bx) - hx, 0)
            dy = np.maximum(np.abs(y - by) - hy, 0)
            dz = np.maximum(z - height, 0)
            # Distance to a face, edge or corner, minus the vehicle radius.
            gap = np.sqrt((dx * dx + dy * dy + dz * dz).min(0)) - RADIUS
            np.minimum(self.cabinets[j], gap, out=self.cabinets[j], where=enabled)
            # Require a consistent side for the entire x extent, even above a low cabinet.
            slab = (dx == 0) & enabled
            self.left[j] &= (~slab | (y >= by + hy + RADIUS)).all(0)
            self.right[j] &= (~slab | (y <= by - hy - RADIUS)).all(0)
            # Require samples in BOTH halves, with the front half visited first.
            first = np.where(slab & (x < bx), ticks, np.inf).min(0)
            last = np.where(slab & (x >= bx), ticks, -np.inf).max(0)
            self.first[j] = np.minimum(self.first[j], first)
            self.last[j] = np.maximum(self.last[j], last)
        self.elapsed += len(trace) - 1

    def summary(self, success: np.ndarray) -> dict:
        """Count complete side passes and summarize successful trajectories only."""
        complete = self.started_before & self.ended_after & (self.first < self.last)
        lateral = (self.left | self.right) & complete & success
        eligible = success & np.isfinite(self.cabinets).all(0)
        ordered = lateral.all(0)
        for j, box in enumerate(self.boxes):
            for k in range(j):
                # Opposite sides of a gate share a crossing plane.
                ordered &= (box[:, 0] == self.boxes[k][:, 0]) | (self.last[k] < self.first[j])
        return dict(
            success_side_pass_eligible=int(eligible.sum()),
            success_side_pass_by_cabinet=lateral.sum(axis=1).tolist(),
            success_side_pass_in_order=int(ordered.sum()),
            all_success_side_pass_in_order=bool(ordered[eligible].all())
            if eligible.any()
            else None,
            success_clearance_m=dict(
                walls=_distribution(self.walls[success]),
                cabinets=_distribution(self.cabinets.min(axis=0)[success]),
                by_cabinet=[_distribution(gap[success]) for gap in self.cabinets],
            ),
        )


def _impact(room: np.ndarray, xyz: np.ndarray, goal: np.ndarray) -> dict:
    """Describe already confirmed first contacts. Room boundaries take precedence on ties."""
    x, y, z = xyz.T
    side = np.abs(y) > room[:, 1] - RADIUS
    face = (x < -1 + RADIUS) | (x > room[:, 0] - RADIUS)
    vertical = (z < RADIUS) | (z > room[:, 2] - RADIUS)
    last = room[:, 8] + room[:, 10]
    for j in range(18, room.shape[1], 5):
        rear = room[:, j] + room[:, j + 2]
        last = np.where(room[:, j + 4] > 0, np.maximum(last, rear), last)
    past = side & (room[:, 12] > 0) & (x > last + RADIUS)
    return dict(
        side_wall=int(side.sum()),
        end_wall=int((~side & face).sum()),
        floor_ceiling=int((~side & ~face & vertical).sum()),
        cabinet=int((~(side | face | vertical)).sum()),
        side_wall_past_last_cabinet=int(past.sum()),
        side_wall_past_last_opposite_goal=int((past & (y * goal[:, 1] < 0)).sum()),
    )


def audit(path: Path, data: Path | None = None) -> dict:
    """Verify episode identity, contact priority, stop windows and lateral passage."""
    meta = json.loads(path.with_suffix(".json").read_text())
    n = meta["n"]
    with np.load(path, allow_pickle=False) as src:
        log = dict(src)
    if meta["split"] == "holdout":
        from aer.holdout import sample as held_out

        room, reset, target, words = held_out(n, meta["layout"])
    else:
        room, reset, target, words = sample(
            n, meta["split"], meta.get("index", 0), layout=meta["layout"]
        )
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
    dwell = np.zeros(n, dtype=int)
    impact = np.zeros((n, 3), np.float32)
    passages = _Passages(room)
    flight = Flight(reset)
    try:
        for i in range(count):
            tick = i + 1
            measured = flight.step(attitude(log["action"][:, i]))
            peak = max(peak, float(np.abs(measured[pending] - state[pending, tick]).max()))
            passages.update(flight.trace, pending)
            hits = contact(room, flight.trace)
            hit = hits.any(axis=0)
            ids = np.flatnonzero(hit & pending)
            if len(ids):
                impact[ids] = flight.trace[hits[:, ids].argmax(axis=0), ids]
            dwell = np.where(arrived(measured, target), dwell + 1, 0)
            stop = np.zeros(n, dtype=bool)
            if tick >= 10:
                stop = (log["stop"][:, tick - 10 : tick] >= 0.5).all(axis=1)
                hover = dwell >= 10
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
    crashed = score == "C"
    result = dict(
        checkpoint=meta["sha256"],
        mode=meta.get("mode", "normal"),
        index=meta.get("index", 0),
        first_contact=_impact(room[crashed], impact[crashed], target[crashed]),
        median_collision_tick_s=float(np.median(length[crashed]) / HZ) if crashed.any() else None,
        trace_hz=PHYSICS_HZ,
        body_radius_m=RADIUS,
        **passages.summary(score == "S"),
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
            with np.load(file, allow_pickle=False) as d:
                scenes = d["scene"]
            if scenes.ndim != 2 or scenes.shape[1] != room.shape[1] or len(scenes) == 0:
                raise ValueError(f"Expected nonempty {room.shape[1]}-column scenes in {file}")
            return {r.tobytes() for r in scenes.astype(room.dtype, copy=False)}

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
    p.add_argument(
        "--data",
        type=Path,
        help="One demonstration directory for this layout with train-*.npz and validation.npz",
    )
    args = p.parse_args()
    print(json.dumps(audit(args.flight, args.data), indent=2))
