"""Re-render logged 4 Hz poses. All map inputs here are exclusively for offline display."""

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scale_nav.clearance import ClearanceSensor, NearFieldSensor, boundaries
from scale_nav.data import load_benchmark
from scale_nav.geometry import benchmark_camera, heading
from scale_nav.navmesh import NavMesh
from scale_nav.render import Camera
from scale_nav.tof import ToFSensor

ROOT = Path(__file__).resolve().parents[1]


def encode(rgb):
    stream = io.BytesIO()
    Image.fromarray(rgb).save(stream, format="JPEG", quality=88, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def find(log, task, policy):
    matches = []
    with log.open() as f:
        for row in map(json.loads, f):
            if (row["scene"], row["episode"], row["policy"]) == (
                task["scene_id"],
                task["episode_id"],
                policy,
            ):
                matches.append(row)
    if len(matches) != 1 or matches[0]["instruction"] != task["instruction"]:
        raise ValueError("Missing or duplicated flight")
    return matches[0]


def replay(camera, mesh, task, log, policy, title):
    row = find(log, task, policy)
    proto = json.loads((log.parent / "summary.json").read_text())["protocol"]
    if proto.get("sensor_noise"):
        raise ValueError("The display expects clean sensor measurements")
    aligned = proto.get("range_geometry", "splat") == "clearance"
    rig = ClearanceSensor(mesh) if aligned else ToFSensor(camera)
    if proto.get("range_geometry") == "near-field":
        rig = NearFieldSensor(mesh, rig)
    frames = []
    for i, pose in enumerate(np.array(row["poses"])):
        pose[2] += row["floor_y_m"]
        cam = benchmark_camera(
            pose,
            task["cam_pitch_deg"],
            task["cam_forward_m"],
            task["start_quat_wxyz"] if i == 0 else None,
        )
        rgb = camera.rgb(*cam, task["hfov_deg"])
        tof = rig.sense(pose)
        wp = None
        if i < len(row["commands"]):
            cmd = row["commands"][i]
            np.testing.assert_allclose(tof.min(axis=(1, 2)), cmd["tof_min_m"], atol=1e-5)
            wp = (pose[:2] + heading(pose[3]) @ np.array(cmd["waypoint"])).round(4).tolist()
        frames.append(
            {
                "image": encode(rgb),
                "tof": (tof * 100).round().astype(int).tolist(),
                "pose": pose.round(5).tolist(),
                "waypoint": wp,
            }
        )
    return {
        "title": title,
        "policy": policy,
        "geometry": proto.get("range_geometry", "splat"),
        "frames": frames,
        "result": row["termination"],
        "success": row["metrics"]["success"],
        "length": round(row["path_length_m"], 2),
        "spl": round(row["metrics"]["spl"], 3),
    }


def main(args):
    (task,) = [
        t
        for t in load_benchmark(args.nav / "refs/ScaleNav")["episodes"]
        if (t["scene_id"], t["episode_id"]) == (args.scene, args.episode)
    ]
    data = args.nav / "data/interior"
    mesh = NavMesh(data / "navmeshes" / (args.scene + ".navmesh"))
    camera = Camera(data / "scenes" / (args.scene + ".gs.ply"))
    segments = boundaries(mesh.area) * [1, -1]
    runs = []
    for trial in args.trial or [
        "JEPA=room/aligned",
        "BC=room/aligned-bc",
        "JEPA=room/splat",
    ]:
        label, key = trial.split("=", 1)
        folder = args.nav / "runs" / key
        log = folder / ("demo/shard-2" if args.demo else "eval") / "episode_results.jsonl"
        run = replay(camera, mesh, task, log, "wp-net-" + str(args.seed), label)
        print(key, run["success"], len(run["frames"]), flush=True)
        runs.append(run)
    payload = {
        "scene": args.scene,
        "task": args.episode,
        "instruction": task["instruction"],
        "edges": segments.round(4).tolist(),
        "runs": runs,
    }
    template = (ROOT / "scripts/room.html").read_text()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    args.output.write_text(template.replace("__REPLAY__", raw))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="Use demo results in shard 2")
    parser.add_argument("--nav", type=Path, default=Path("/nav"))
    parser.add_argument("--scene", default="0058_839911")
    parser.add_argument("--episode", default="base_mixed_v4__seg_00001")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--trial", action="append", help="Label=relative run directory under /nav/runs"
    )
    parser.add_argument("--output", type=Path, default=Path("/nav/runs/room/flight.html"))
    main(parser.parse_args())
