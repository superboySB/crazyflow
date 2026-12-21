"""Re-simulate the saved 500 Hz commands, render every 25th physics pose, and replay ToF."""

import argparse
import json
from itertools import groupby
from pathlib import Path

import numpy as np
import shapely as sh
from PIL import Image

from scale_nav.clearance import ClearanceSensor
from scale_nav.data import load_benchmark
from scale_nav.geometry import benchmark_camera, habitat_poses
from scale_nav.navmesh import NavMesh
from scale_nav.render import Camera
from scale_nav.rollout import first_contact, xz
from scripts.detour_cases import MANIFEST, ROOT
from scripts.fly_detours import scenario


def rgb(camera, t, pose, initial):
    optical = benchmark_camera(
        pose, t["cam_pitch_deg"], t["cam_forward_m"], t["start_quat_wxyz"] if initial else None
    )
    return camera.rgb(*optical, t["hfov_deg"])


def simulate(row, m, flight):
    if row["termination"] != "model_stop" or not row["metrics"]["success"]:
        raise ValueError("Expected a successful closed-loop run")
    p = np.array(row["poses"])
    nominal = p[0].copy()
    trace = [flight.reset(nominal)]
    for c in row["commands"]:
        segment = flight.step(c["issued_action3"])
        trace.extend(segment)
    path = np.array(trace)
    np.testing.assert_allclose(path[::125], p, atol=2e-4, rtol=0)
    if m.first_collision(path[:, :2] * [1, -1]) is not None:
        raise ValueError("Unsafe replay")
    return path[::25]


def verify_impact(row, mesh, flight):
    """Re-integrate the bypass branch up to first contact, including its sub-tick time."""
    poses = row["poses"]
    pose = flight.reset(np.array(poses[0]))
    for i, cmd in enumerate(row["commands"]):
        segment = np.vstack([pose, flight.step(cmd["issued_action3"])])
        hit = mesh.first_collision(xz(segment))
        if hit is None:
            pose = segment[-1]
            np.testing.assert_allclose(pose, poses[i + 1], atol=2e-4, rtol=0)
            continue
        if not hit or i != len(poses) - 2:
            raise ValueError("Premature impact")
        contact, fraction = first_contact(mesh, segment[hit - 1], segment[hit])
        np.testing.assert_allclose(contact, poses[-1], atol=3e-4, rtol=0)
        elapsed = (i + (hit - 1 + fraction) / (len(segment) - 1)) / 4
        np.testing.assert_allclose(elapsed, row["elapsed_s"], atol=2e-3, rtol=0)
        return
    raise ValueError("Missing bypass impact")


def replay(camera, mesh, t, a, case, flight):
    name = case["policy"]

    def log(n):
        return json.loads((a.flights / (case["id"] + "__" + n + ".json")).read_bytes())

    row, direct = log(name), log(name + "-direct")
    if any(
        x["episode"] != case["id"] or x["instruction"] != t["instruction"] for x in [row, direct]
    ):
        raise ValueError("Wrong episode or instruction")
    initial = habitat_poses(t["start_xyz"], t["start_quat_wxyz"])
    initial[2] += t["cam_height_m"] - mesh.floor_y
    np.testing.assert_allclose(initial, row["poses"][0], atol=1e-5)
    if (
        row["poses"][0] != direct["poses"][0]
        or row["binding"]["checkpoint_sha256"] != direct["binding"]["checkpoint_sha256"]
    ):
        raise ValueError("Mismatch between primary and bypass flight")
    if direct["termination"] != "collision" or row["seed"] != direct["seed"]:
        raise ValueError("No paired collision")
    verify_impact(direct, mesh, flight)
    poses = simulate(row, mesh, flight)
    rig = ClearanceSensor(mesh)
    output = a.output / case["id"]
    output.mkdir(parents=True, exist_ok=True)
    ranges = []
    for i, p in enumerate(poses):
        world = p.copy()
        world[2] += mesh.floor_y
        d = rig.sense(world)
        if i % 5 == 0 and i // 5 < len(row["commands"]):
            np.testing.assert_allclose(
                d.min((1, 2)), row["commands"][i // 5]["tof_min_m"], atol=3e-4
            )
        ranges.append(d)
        Image.fromarray(rgb(camera, t, world, i == 0)).save(output / f"{i:03d}.jpg", quality=95)
    print(name, case["id"], len(poses), "frames", flush=True)
    area = sh.transform(mesh.area, lambda pts: pts * [1, -1])
    payload = {
        "case": case,
        "goal": (np.array(t["goal_xyz"])[[0, 2]] * [1, -1]).tolist(),
        "poses": poses.tolist(),
        "tof": (np.asarray(ranges) * 100).round().astype(int).tolist(),
        "area": sh.geometry.mapping(area),
        "flight": row,
        "direct": direct,
    }
    (output / "clip.json").write_text(json.dumps(payload, allow_nan=False))


def main(a):
    refs = {
        (t["scene_id"], t["episode_id"]): t
        for t in load_benchmark(a.nav / "refs/ScaleNav")["episodes"]
    }
    cases = json.loads(a.cases.read_bytes())
    if not a.survey:
        from scale_nav.flight import Flight

        flight = Flight()
        selected = {t["id"]: t for t in json.loads(a.selected.read_bytes())}
        cases = [{**c, **selected[c["id"]]} for c in cases if c["id"] in selected]
        if len(cases) != len(selected):
            raise ValueError("Unknown episode")
    a.output.mkdir(parents=True, exist_ok=True)
    for k, (s, group) in enumerate(groupby(cases, key=lambda c: c["scene"])):
        if k % a.shards != a.shard:
            continue
        base = a.nav / "data/interior"
        mesh = NavMesh(base / "navmeshes" / (s + ".navmesh"))
        cam = Camera(base / "scenes" / (s + ".gs.ply"))
        for c in group:
            t = scenario(refs[s, c["episode"]], c)
            if a.survey:
                pose = habitat_poses(t["start_xyz"], t["start_quat_wxyz"])
                pose[2] += t["cam_height_m"]
                Image.fromarray(rgb(cam, t, pose, True)).save(
                    a.output / (c["id"] + ".jpg"), quality=90
                )
            else:
                replay(cam, mesh, t, a, c, flight)
        del cam


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nav", type=Path, default=Path("/nav"))
    p.add_argument("--cases", type=Path, default=MANIFEST)
    p.add_argument("--selected", type=Path, default=ROOT / "assets/detours/playlist.json")
    p.add_argument("--flights", type=Path, default=ROOT / "reports/detours")
    p.add_argument("--output", type=Path, default=Path("/nav/runs/detours/clips"))
    p.add_argument("--survey", action="store_true")
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    main(p.parse_args())
