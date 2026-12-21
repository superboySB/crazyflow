"""Fly a frozen list of short detours. Goal and boundary metadata stay on the simulator side."""

import argparse
import hashlib
import json
from dataclasses import replace
from itertools import groupby
from pathlib import Path

import numpy as np
import shapely as sh

from scale_nav.clearance import ClearanceSensor
from scale_nav.data import load_benchmark
from scale_nav.evaluate import available_tasks
from scale_nav.rollout import xz
from scale_nav.waypoint_client import WaypointClient
from scripts import evaluate_full as ev
from scripts.detour_cases import MANIFEST, ROOT, obstruction


class Direct(WaypointClient):
    """Same visual controller and tracker, execute its nominal command without the guard."""

    def act(self, *args, **kwargs):
        result = super().act(*args, **kwargs)
        return result if result.stop else replace(result, delta=result.base.copy())


def scenario(t, c):
    if t["scene_id"] != c["scene"] or t["episode_id"] != c["episode"]:
        raise ValueError("Unmatched benchmark target")
    return dict(
        t, start_xyz=c["start_xyz"], start_quat_wxyz=c["start_quat_wxyz"], episode_id=c["id"]
    )


def rows(args):
    b = load_benchmark(args.nav / "refs/ScaleNav")
    tasks = {(t["scene_id"], t["episode_id"]): t for t in b["episodes"]}
    if args.standard:
        if args.only or args.demo:
            raise ValueError("Cannot select detours on the original benchmark")
        scenes = sorted({s for s, _ in tasks})[args.shard :: args.shards]
        batch = [t for (s, _), t in tasks.items() if s in scenes]
        return prepare(b, batch, args.nav)
    cases = json.loads(args.cases.read_bytes())
    ids = [c["id"] for c in cases]
    if len(set(ids)) != len(cases) or not cases:
        raise ValueError("Invalid case IDs")
    if args.demo:
        args.only = [
            x["id"] for x in json.loads((ROOT / "assets/detours/playlist.json").read_bytes())
        ]
    if args.only:
        if not set(args.only) <= set(ids):
            raise ValueError("Unknown case")
        cases = [c for c in cases if c["id"] in args.only]
    selected = sorted({c["scene"] for c in cases})[args.shard :: args.shards]
    batch = [scenario(tasks[c["scene"], c["episode"]], c) for c in cases if c["scene"] in selected]
    return prepare(b, batch, args.nav)


def prepare(b, batch, nav):
    prepared, missing = available_tasks({**b, "episodes": batch}, nav / "data/interior")
    if missing or len(batch) != len(prepared):
        raise ValueError(f"Missing assets {missing}")
    return prepared


def path_metrics(mesh, row):
    p = xz(row["poses"])
    chord = sh.LineString([p[0], p[-1]])
    obs = obstruction(mesh, p[0], p[-1])
    correction = [
        np.linalg.norm(np.subtract(c["issued_action3"], c["base"])[:2]) for c in row["commands"]
    ]
    return {
        "chord_blocked_m": 0.0 if obs is None else obs["blocked_m"],
        "chord_depth_m": 0.0 if obs is None else obs["depth_m"],
        "deviation_m": float(sh.distance(sh.points(p), chord).max()),
        "guard_steps": sum(int(z > 0.01) for z in correction),
    }


def main(a):
    if not 0 <= a.shard < a.shards:
        raise ValueError("Bad shard")
    clients = {}
    meta = {}
    for binding in a.policy:
        name, port = binding.split("=")
        if name in clients or not name.replace("-", "").isalnum():
            raise ValueError("Policy names must be unique")
        cls = Direct if name.endswith("-direct") else WaypointClient
        client = cls("http://127.0.0.1:" + str(int(port)), "tof")
        client.band = True
        info = ev.service_health(name, client)
        if (
            info["tracker"] != "copy"
            or info["shuffle"]
            or info["planner"] != "tof"
            or not info["carry_waypoint"]
            or info["text_split"] != "benchmark"
            or info["tof_sha256"]
            != hashlib.sha256(
                (ROOT / "assets/tof/transition-progress-static.pt").read_bytes()
            ).hexdigest()
        ):
            raise ValueError("Expected a band policy with the static controller")
        clients[name] = client
        meta[name] = dict(info, direct=cls is Direct)
    out = a.output
    out.mkdir(exist_ok=True, parents=True)
    tasks = rows(a)
    config = {
        "mode": "dynamics",
        "max_steps": 100,
        "stop_threshold": 0.5,
        "stop_confirmations": 2,
        "cases": "benchmark" if a.standard else hashlib.sha256(a.cases.read_bytes()).hexdigest(),
        "policies": meta,
        "geometry": "clearance",
        "braking_band": True,
    }
    cfg = out / f"config-{a.shard}.json"
    if cfg.exists() and json.loads(cfg.read_bytes()) != config:
        raise ValueError("Changed policy or geometry. Choose a new output.")
    ev.save(cfg, config)
    flight = ev.make_flight()
    for scene, group in groupby(tasks, key=lambda t: t["scene_id"]):
        camera, mesh = ev.load_scene(a.nav / "data/interior", scene)
        rig = ClearanceSensor(mesh)
        for t in group:
            for name, client in clients.items():
                file_id = (scene + "-" if a.standard else "") + t["episode_id"]
                path = out / (file_id + "__" + name + ".json")
                if path.exists():
                    r = json.loads(path.read_bytes())
                    if r["binding"] != meta[name] or r["cases_sha256"] != config["cases"]:
                        raise ValueError("Different policy or case list")
                else:
                    r = ev.run_one(t, name, client, camera, mesh, flight, 100, None, rig)
                    r.update(
                        binding=meta[name],
                        cases_sha256=config["cases"],
                        detour=path_metrics(mesh, r),
                    )
                    ev.save(path, r)
                ev.check_row(r, (scene, t["episode_id"], name), config)
                print(
                    t["episode_id"],
                    name,
                    r["termination"],
                    r["metrics"]["success"],
                    round(r["detour"]["chord_blocked_m"], 3),
                    flush=True,
                )
        del rig, camera, mesh


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nav", type=Path, default=Path("/nav"))
    p.add_argument("--cases", type=Path, default=MANIFEST)
    p.add_argument("--output", type=Path, default=Path("/nav/runs/detours/flights"))
    p.add_argument(
        "--policy",
        action="append",
        required=True,
        help="name=port. Suffix -direct bypasses avoidance",
    )
    p.add_argument("--standard", action="store_true", help="Run the complete original 157 tasks")
    p.add_argument("--only", nargs="+")
    p.add_argument("--demo", action="store_true", help="Fly the five published starts only")
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    main(p.parse_args())
