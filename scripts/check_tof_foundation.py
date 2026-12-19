"""Isolated lower-controller test on demonstration scenes with matching Detour meshes.

Each rollout uses the true demonstration endpoint expressed in the current
body frame. Neither instructions nor images are supplied. This measures
local tracking and collisions, not language or semantic task success.

The 38 demonstration scenes have 272 train and 8 validation episodes.
Detour geometry is used only for the floor, collision scoring, and offline
analysis. The network receives only four ToF maps, the body-relative point,
the shared tracker command and the previously issued command. The direct
tracker has no obstacle input.

Each 4 Hz command runs 125 physics ticks. A swept collision ends the episode
before the next boundary can count as reached. Reaching is a horizontal
endpoint distance at most 0.75 m at a legal command boundary. After 100
commands, a final 20-command XY diameter at most 0.25 m counts as stalled.
The other unfinished episodes time out.

For direct tracking run the simulation with --source, --scenes, --meshes
and --output. For neural policies also pass --policy and --checkpoint.
Start the matching worker with --serve, --output, --policy and --checkpoint
in the Torch environment first. The two processes share a Unix socket in
the output directory. Each worker exits when that simulation disconnects.
Use --compare on the complete output directory to check all paired runs.
"""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scale_nav.data import load_benchmark, load_episodes
from scale_nav.geometry import habitat_poses, heading
from scale_nav.rollout import LIMITS, first_contact, xz
from scale_nav.tof import BODY_RAYS, ToFSensor
from scale_nav.waypoint_tracking import track


def select(episodes, meshes, excluded):
    groups = defaultdict(list)
    for ep in episodes:
        if ep.scene_id in meshes and ep.scene_id not in excluded:
            groups[ep.scene_id].append(ep)
    return dict(sorted(groups.items()))


def dataset(args):
    excluded = set(load_benchmark(args.source)["assets"])
    meshes = {p.stem: p for p in args.meshes.glob("*.navmesh")}
    groups = select(load_episodes(args.source), meshes, excluded)
    if len(excluded) != 45 or len(groups) != 38 or sum(map(len, groups.values())) != 280:
        raise ValueError("Expected 38 demonstration scenes, 280 episodes and 45 held-out scenes")
    return groups, meshes


def read_sensor(path):
    """Read only the four SplatData fields required by the production sensor."""
    from plyfile import PlyData

    vertices = PlyData.read(path)["vertex"]

    def matrix(columns):
        return np.column_stack([vertices[k] for k in columns])

    splats = SimpleNamespace(
        means=matrix("xyz"),
        log_scales=matrix(["scale_0", "scale_1", "scale_2"]),
        quats=matrix(["rot_0", "rot_1", "rot_2", "rot_3"]),
        logit_opacities=vertices["opacity"],
    )
    return ToFSensor(SimpleNamespace(splats=splats))


def pose_path(ep):
    return habitat_poses(ep.body_positions, ep.quats)


def scan_train(args):
    """Compare horizontal mid-row returns with baked clearances on train only.

    Project 4 central rows per column onto its horizontal ray and keep the
    nearest. Walkable boundaries are a proxy for horizontal clearance, not
    obstacle surfaces. A ray crossing a boundary obliquely can have excess
    range well above the baked radius.
    """
    import shapely as sh

    from scale_nav.navmesh import NavMesh

    groups, meshes = dataset(args)
    samples, radii = [], {}
    rays = BODY_RAYS[:, 2:6, :, :2]
    radial = np.linalg.norm(rays, axis=-1)
    local = (rays[:, 0] / radial[:, 0, :, None]).reshape(-1, 2) * [1, -1]
    for scene, episodes in groups.items():
        train = [e for e in episodes if e.split == "train"]
        if not train:
            continue
        mesh = NavMesh(meshes[scene])
        radii[scene] = mesh.radius
        sensor = read_sensor(args.scenes / (scene + ".gs.ply"))
        for e in train:
            poses = pose_path(e)
            for p in poses[np.linspace(0, len(poses) - 1, 5, dtype=int)]:
                lengths = (sensor.sense(p)[:, 2:6, :] * radial).min(axis=1).ravel()
                source = np.broadcast_to(xz(p), (32, 2))
                end = source + (local @ heading(p[3]).T) * [4, -4]
                lines = sh.linestrings(np.stack([source, end], axis=1))
                contact = sh.intersection(lines, mesh.area.boundary)
                distances = sh.distance(sh.Point(xz(p)), contact)
                samples.append(np.column_stack([distances, lengths]))
    ref, observed = np.vstack(samples).T
    result = {"radii_m": radii, "poses": len(samples), "columns": len(ref), "bins": []}
    for low, high in [(0, 0.25), (0.25, 0.65), (0.65, 1.25), (1.25, 2.0)]:
        used = (ref >= low) & (ref < high)
        result["bins"].append(
            {
                "interval_m": [low, high],
                "count": int(used.sum()),
                "tof_minus_boundary_m_p10_50_90": np.percentile(
                    observed[used] - ref[used], [10, 50, 90]
                ).tolist(),
                "fraction_excess_over_0.5m": float(np.mean(observed[used] - ref[used] > 0.5)),
            }
        )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "train-clearance.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(result["bins"])


# Keep torch and the simulator in their own package environments. One local
# worker accepts a single simulation process and exits when it disconnects.
def serve(args):
    from multiprocessing.connection import Listener

    import torch

    torch.set_num_threads(1)
    if args.policy == "net":
        from scale_nav.tof_policy import LocalPlanner

        planner = LocalPlanner(args.checkpoint, mode="net")
    elif args.policy == "transition":
        from scale_nav.tof_transition import TransitionPlanner

        planner = TransitionPlanner(args.checkpoint)
    elif args.policy == "foundation":
        from scale_nav.tof_foundation import FoundationPlanner

        planner = FoundationPlanner(args.checkpoint)
    else:
        raise ValueError("Direct tracking has no worker")
    with Listener(str(args.socket), family="AF_UNIX") as listener:
        print(f"Serving {args.policy}", flush=True)
        with listener.accept() as conn:
            conn.send_bytes(json.dumps([args.policy, checksum(args.checkpoint)]).encode())
            while True:
                try:
                    request = conn.recv_bytes(264 * 8)
                except EOFError:
                    break
                values = np.frombuffer(request, dtype="<f8")
                if values.shape != (264,):
                    raise ValueError("Wrong sensor/command packet")
                action = planner(
                    values[:256].reshape(4, 8, 8).astype(np.float32),
                    values[256:258].copy(),
                    values[258:261].copy(),
                    values[261:].copy(),
                )
                conn.send_bytes(np.asarray(action, dtype="<f8").tobytes())


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def request(conn, ranges, waypoint, base, previous):
    packet = np.concatenate((ranges.ravel(), waypoint, base, previous)).astype("<f8")
    conn.send_bytes(packet.tobytes())
    return np.frombuffer(conn.recv_bytes(3 * 8), dtype="<f8")


MAX_COMMANDS = 100
GOAL_M = 0.75
STALL_WINDOW = 20
STALL_M = 0.25


def stalled(poses):
    if len(poses) <= STALL_WINDOW:
        return False
    xy = np.asarray(poses[-(STALL_WINDOW + 1) :])[:, :2]
    diameter = np.linalg.norm(xy[:, None] - xy[None, :], axis=-1).max()
    return bool(diameter <= STALL_M)


def simulate(path, mesh, flight, sensor=None, planner=None):
    """Supply the exact relative endpoint at every control boundary."""
    start = path[0].copy()
    start[2] -= mesh.floor_y
    pose = flight.reset(start)
    if not mesh.contains(xz(pose)) or np.linalg.norm(start[:3] - pose[:3]) > 1e-4:
        raise ValueError("Invalid demonstration start")
    target = path[-1, :2]
    poses = [pose]
    actions = []
    previous = np.zeros(3)
    hit = fraction = None
    travel = 0.0
    while True:
        point = heading(pose[3]).T @ (target - pose[:2])
        if np.linalg.norm(point) <= GOAL_M:
            reason = "reached"
            break
        if len(actions) >= MAX_COMMANDS:
            reason = "stalled" if stalled(poses) else "timeout"
            break
        base = track(point)
        if planner is None:
            delta = base
        else:
            world = pose.copy()
            world[2] += mesh.floor_y
            ranges = sensor.sense(world)
            delta = np.asarray(planner(ranges, point, base, previous), dtype=float)
        if delta.shape != (3,) or not np.isfinite(delta).all():
            raise ValueError("Invalid action")
        previous = np.clip(delta, -LIMITS, LIMITS)
        trace = np.vstack([pose, flight.step(previous)])
        hit = mesh.first_collision(xz(trace))
        if hit is not None:
            if hit == 0:
                raise RuntimeError("Starting outside the mesh")
            trace = trace[: hit + 1]
            trace[-1], fraction = first_contact(mesh, trace[-2], trace[-1])
        travel += float(np.linalg.norm(np.diff(trace[:, :2], axis=0), axis=1).sum())
        pose = trace[-1]
        actions.append(previous)
        poses.append(pose)
        if hit is not None:
            reason = "collision"
            break
    distances = np.linalg.norm(np.asarray(poses)[:, :2] - target, axis=1)
    return {
        "termination": reason,
        "steps": len(actions),
        "collision_tick": hit,
        "collision_tick_fraction": fraction,
        "initial_distance_m": float(distances[0]),
        "final_distance_m": float(distances[-1]),
        "closest_legal_distance_m": float(np.min(distances if hit is None else distances[:-1])),
        "path_length_m": travel,
        "poses": np.asarray(poses).tolist(),
        "goal_xy_m": target.tolist(),
        "issued_action3": np.asarray(actions).tolist(),
    }


def group_stats(rows):
    counts = {
        k: sum(row["termination"] == k for row in rows)
        for k in ("reached", "collision", "stalled", "timeout")
    }
    if sum(counts.values()) != len(rows) or not rows:
        raise ValueError("Empty or invalid trajectory group")
    return {
        "episodes": len(rows),
        "scenes": len({row["scene"] for row in rows}),
        **counts,
        "reached_fraction": counts["reached"] / len(rows),
        "collision_fraction": counts["collision"] / len(rows),
        "median_steps": float(np.median([row["steps"] for row in rows])),
        "median_final_distance_m": float(np.median([row["final_distance_m"] for row in rows])),
    }


def summarize(rows):
    return {
        k: group_stats(subset)
        for k, subset in {
            "all": rows,
            "train": [r for r in rows if r["split"] == "train"],
            "val": [r for r in rows if r["split"] == "val"],
            "blocked": [r for r in rows if r["line_blocked"]],
            "clear": [r for r in rows if not r["line_blocked"]],
        }.items()
        if subset
    }


def run(args):
    from contextlib import nullcontext
    from functools import partial
    from multiprocessing.connection import Client

    from scale_nav.flight import Flight
    from scale_nav.navmesh import NavMesh

    groups, meshes = dataset(args)
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "policy": args.policy,
        "checkpoint_sha256": checksum(args.checkpoint) if args.checkpoint else None,
        "dynamics": "crazyflow_cf21b_500",
        "endpoint_radius_m": GOAL_M,
        "max_commands": MAX_COMMANDS,
        "stall_window_steps": STALL_WINDOW,
        "stall_diameter_m": STALL_M,
    }
    rows = []
    worker = (
        Client(str(args.socket), family="AF_UNIX") if args.policy != "direct" else nullcontext()
    )
    with worker as conn:
        planner = None
        if conn is not None:
            if json.loads(conn.recv_bytes()) != [args.policy, metadata["checkpoint_sha256"]]:
                raise ValueError("Wrong local worker")
            planner = partial(request, conn)
        flight = Flight()
        for scene, episodes in groups.items():
            mesh = NavMesh(meshes[scene])
            sensor = read_sensor(args.scenes / (scene + ".gs.ply")) if planner else None
            for ep in episodes:
                path = pose_path(ep)
                if mesh.first_collision(xz(path)) is not None:
                    raise ValueError(f"Demonstration leaves walkable area: {ep.episode_id}")
                row = {
                    "episode": ep.episode_id,
                    "scene": scene,
                    "split": ep.split,
                    "policy": args.policy,
                    "floor_y_m": mesh.floor_y,
                    "radius_m": mesh.radius,
                    "line_blocked": mesh.first_collision(xz(path[[0, -1]])) is not None,
                    **simulate(path, mesh, flight, sensor, planner),
                }
                rows.append(row)
            print(args.policy, scene, len(rows), flush=True)
    out = args.output / f"{args.policy}.jsonl"
    out.with_suffix(".partial").write_text(
        "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows)
    )
    out.with_suffix(".partial").replace(out)
    report = {**metadata, "groups": summarize(rows)}
    (args.output / f"{args.policy}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(report, allow_nan=False))


def paired(rows_a, rows_b):
    """Count changes while enforcing identical starts and targets."""
    labels = ("reached", "collision", "stalled", "timeout")
    counts = {a: {b: 0 for b in labels} for a in labels}
    for old, new in zip(rows_a, rows_b, strict=True):
        if any(
            old[k] != new[k] for k in ("scene", "episode", "split", "line_blocked", "goal_xy_m")
        ) or not np.allclose(old["poses"][0], new["poses"][0], rtol=0, atol=1e-6):
            raise ValueError("Unpaired policy trajectories")
        counts[old["termination"]][new["termination"]] += 1
    return counts


def compare(output):
    runs = {}
    results = {}
    for policy in ("direct", "net", "foundation"):
        report = json.loads((output / f"{policy}.json").read_bytes())
        rows = [json.loads(line) for line in (output / f"{policy}.jsonl").read_text().splitlines()]
        if (
            report["policy"] != policy
            or report["groups"] != summarize(rows)
            or len({(r["scene"], r["episode"]) for r in rows}) != 280
            or len(rows) != 280
            or any(r["policy"] != policy for r in rows)
        ):
            raise ValueError(f"Inconsistent {policy} report")
        runs[policy] = rows
        results[policy] = report
    pairs = {
        f"{a}_to_{b}": paired(runs[a], runs[b])
        for a, b in [("direct", "net"), ("direct", "foundation"), ("net", "foundation")]
    }
    report = {"policies": results, "paired_counts": pairs}
    (output / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(pairs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--scenes", type=Path)
    parser.add_argument("--meshes", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--policy", choices=["direct", "net", "foundation", "transition"], default="direct"
    )
    parser.add_argument("--checkpoint", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--serve", action="store_true", help="One-shot CPU planner worker in the Torch environment"
    )
    group.add_argument(
        "--scan-train",
        action="store_true",
        help="Compare measured ranges and baked boundaries on train",
    )
    group.add_argument("--compare", action="store_true", help="Check complete paired output files")
    args = parser.parse_args()
    if args.compare:
        compare(args.output)
        return
    args.socket = args.output / (args.policy + ".sock")
    if not args.serve and not all([args.meshes, args.scenes, args.source]):
        parser.error("Simulation requires --meshes, --scenes and --source")
    if (args.policy != "direct") != (args.checkpoint is not None):
        parser.error("All neural policies require --checkpoint")
    if args.serve:
        args.output.mkdir(parents=True, exist_ok=True)
        serve(args)
    elif args.scan_train:
        scan_train(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
