"""Collect train-only privileged BC demonstrations by flying PEAR motion blocks.

The oracle can read ground truth to choose the next action. Only the public
observation immediately before that action enters the demonstration file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import shapely as sh

from aer_pear.control import ADVANCE_M, MARGIN_M, YAW_DEG, ranges
from aer_pear.tasks import PUBLIC, split_rooms, unit, wrap
from scale_nav.rollout import xz


def choose(rows, n=20):
    """Quota per room, drawing matched pairs before difficulty-stratified singles."""
    if n < 1:
        raise ValueError("Invalid room quota")
    rooms = defaultdict(list)
    split = split_rooms(json.loads(PUBLIC.read_bytes())["scenes"])
    for row in rows:
        if row["split"] == "train":
            if split.get(row["scene_id"]) != "train":
                raise ValueError("An evaluation room was marked as training")
            rooms[row["scene_id"]].append(row)
    if len(rooms) != 30 or sum(map(len, rooms.values())) != 3207:
        raise ValueError("Expected the full training panel")
    order = []
    for _, pool in sorted(rooms.items()):

        def rank(row):
            return hashlib.sha256(("bc-v1/" + row["id"]).encode()).digest()

        pending = sorted(pool, key=rank)
        pairs = defaultdict(list)
        for row in pending:
            if row["pair"]:
                pairs[row["pair"]].append(row)
        chosen = {}
        for a, b in list(pairs.values())[: n // 5]:
            chosen[a["id"]] = a
            chosen[b["id"]] = b

        def fill(predicate, target, pending=pending, chosen=chosen):
            missing = target - sum(bool(predicate(r)) for r in chosen.values())
            for r in pending:
                if missing <= 0 or len(chosen) >= n:
                    break
                if r["id"] not in chosen and predicate(r):
                    chosen[r["id"]] = r
                    missing -= 1

        fill(lambda r: r["straight"], n // 5)
        fill(lambda r: r["strict"] and not r["straight"], n // 4)
        fill(lambda r: not r["straight"], n)
        fill(lambda r: True, n)
        order.extend(chosen.values())
    return order


def expert(env):
    """Use the same semantic stopping rule as the scorer, and follow a visibility path.

    Probe each discrete turn's frontal clearance. A short lookahead along
    the geodesic avoids steering directly into an obstacle. These probes
    only rank actions; execution uses FlightEnv.step with the real guard.
    """
    from awm.habitat_extensions.semantic_goal import evaluate_semantic_goal

    from scale_nav.geometry import to_habitat

    pos, yaw = to_habitat(env.pose)
    pos[1] += env.mesh.floor_y
    if evaluate_semantic_goal(pos, yaw, env.task, fallback_radius_m=1.25, require_facing=False)[
        "contract_success"
    ]:
        return 0
    start = xz(env.pose)
    goal = np.asarray(env.task["goal_xyz"])[[0, 2]]
    path = env.mesh.shortest_path(start, goal)
    aim = np.asarray(sh.LineString(path).interpolate(1.26).coords[0]) - start
    heading = -env.pose[3]
    target = wrap(np.arctan2(aim[1], aim[0]) - heading)
    if abs(target) > np.deg2rad(81):
        return 9 if target > 0 else 8
    costs = []
    for code in range(1, 8):
        turn = np.radians(YAW_DEG[code])
        pose = env.pose.copy()
        pose[3] -= turn
        front = float(ranges(env.sensor.sense(pose))[0])
        reach = np.clip(front - MARGIN_M, 0.0, ADVANCE_M)
        delta = reach * unit(heading + turn)
        error = abs(wrap(target - turn))
        cost = np.linalg.norm(aim - delta) + 0.25 * error - 0.07 * min(2.0, front)
        if reach < 0.16:
            cost += 1
        if not env.mesh.area.covers(sh.LineString([start, start + delta])):
            cost += 3
        if len(env.poses) > 10 and reach > 0.1:
            # Discourage repeatedly reversing out of the same corner.
            cost += 0.35 * (np.linalg.norm(start + delta - xz(env.poses[-10])) < 0.3)
        costs.append(cost)
    return int(np.argmin(costs)) + 1


def fly(row, world):
    from aer_pear.env import FlightEnv
    from aer_pear.protocol import action
    from aer_pear.simulator import encode

    env = FlightEnv(row, world=world, turns=10, guard=True)
    samples = []
    actions = []
    try:
        obs = env.open()
        while not obs["done"]:
            code = expert(env)
            samples.append(
                {
                    "image": encode(obs["images"][0]),
                    "state": obs["state"],
                    "instruction": obs["instruction"],
                }
            )
            actions.append(code)
            obs = env.step(action(code))
        success = bool(env.metrics["success"])
        if len(actions) > 10 or len(env.commands) > 100 or (success and actions[-1] != 0):
            raise ValueError("Inconsistent episode termination")
        result = {
            "id": row["id"],
            "scene": row["scene_id"],
            "success": success,
            "reason": env.reason,
            "turns": len(actions),
            "ticks": len(env.commands),
            "side_cue": row["side_cue"],
            "pair": row["pair"],
            "blocked": row["blocked"],
            "strict": row["strict"],
            "straight": row["straight"],
            "spl": env.metrics["spl"],
        }
        return result, {"id": row["id"], "observations": samples, "actions": actions}
    finally:
        env.close()


def publish(path, record):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
    temp.replace(path)


def main():
    from aer_pear.env import World

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/nav/runs"))
    parser.add_argument("--per-room", type=int, default=20)
    args = parser.parse_args()
    raw = (args.root / "tasks.json").read_bytes()
    rows = choose(json.loads(raw), args.per_room)
    names = [r["id"] for r in rows]
    if len(names) != len(set(names)) or any(
        Path(x).name != x or x in {"", ".", ".."} for x in names
    ):
        raise ValueError("Invalid task keys")
    folder = args.root / "expert"
    folder.mkdir(exist_ok=True)
    status = args.root / "expert-summary.json"
    summary = {
        "tasks_sha256": hashlib.sha256(raw).hexdigest(),
        "selection": "bc-v1",
        "per_room": args.per_room,
        "total": len(rows),
    }
    done = []
    if status.exists():
        old = json.loads(status.read_bytes())
        done = old["attempts"]
        if any(old[k] != v for k, v in summary.items()) or names[: len(done)] != [
            r["id"] for r in done
        ]:
            raise ValueError("Changed task manifest or BC selection")
    if (
        {p.stem for p in folder.glob("*.json")}
        - {r["id"] for r in done if r["success"]}
        - set(names[len(done) : len(done) + 1])
    ):
        raise ValueError("Untracked demonstrations in output directory")
    if not all((folder / (r["id"] + ".json")).is_file() for r in done if r["success"]):
        raise ValueError("Missing demonstration")
    world = World(camera_cache=1)
    coverage = Counter(r["scene"] for r in done if r["success"])
    for row in rows[len(done) :]:
        result, demo = fly(row, world)
        path = folder / (row["id"] + ".json")
        if result["success"]:
            publish(path, demo)
            coverage[result["scene"]] += 1
        elif path.exists():
            raise ValueError(f"Unexpected failed demonstration file {path}")
        done.append(result)
        publish(
            status,
            dict(summary, success=sum(coverage.values()), coverage=dict(coverage), attempts=done),
        )
        print(
            len(done),
            "/",
            len(rows),
            row["id"],
            result["reason"],
            result["success"],
            demo["actions"],
            "total",
            sum(coverage.values()),
            flush=True,
        )


if __name__ == "__main__":
    main()
