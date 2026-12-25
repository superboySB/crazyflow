"""Run paired HabitatGS-LN flights using the simulator from scale-nav 39ca5980.

Put that checkout and ScaleNav/src on PYTHONPATH. Services run separately.
Use one output directory per case list. Independent policies or disjoint
scene shards can write to the same directory. The camera hashes cover every
pose, including the terminal post-collision or timeout image.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from itertools import groupby
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import Any

import numpy as np

UPSTREAM = "39ca5980cbe8a19fe6b389bbcc1dbff0d5911886"
SETTINGS = dict(mode="dynamics", max_steps=100, stop_threshold=0.5, stop_confirmations=2)
FAMILIES = {"jepa": "metric_jepa", "bc": "metric_bc", "tinyj": None, "tinyb": None}


def _publish(path: Path, value: dict) -> None:
    """Link a complete file atomically, allowing other shards to write identical metadata."""
    with NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as out:
        tmp = Path(out.name)
        json.dump(value, out, allow_nan=False)
    try:
        try:
            path.hardlink_to(tmp)
        except FileExistsError:
            if json.loads(path.read_bytes()) != value:
                raise ValueError(
                    f"Conflicting record at {path}. Use a new output directory."
                ) from None
    finally:
        tmp.unlink()


def identify(name: str) -> tuple[str, int]:
    """Separate the training seed from the policy family. Episode seeds are independent."""
    match = re.fullmatch(r"(jepa|bc|tinyj|tinyb)(0|[1-9][0-9]*)", name)
    if not match:
        raise ValueError(f"Invalid policy name {name}")
    return match[1], int(match[2])


def _binding(name: str, info: dict, direct: bool) -> dict:
    family, seed = identify(name)
    required = {"ok": True, "seed": seed}
    if direct:
        required.update(kind=name)
    else:
        required.update(
            upper=FAMILIES[family],
            tracker="copy",
            planner="tof",
            carry_waypoint=True,
            shuffle=False,
            text_split="benchmark",
        )
    digests = ["checkpoint_sha256"] if direct else ["checkpoint_sha256", "tof_sha256"]
    if (
        (FAMILIES[family] is None) != direct
        or any(info.get(k) != v for k, v in required.items())
        or any(not re.fullmatch("[a-f0-9]{64}", info.get(k, "")) for k in digests)
    ):
        raise ValueError(f"Unexpected /health for {name}: {info}")
    return dict(info, direct=direct, braking_band=not direct)


def _clients(args: argparse.Namespace) -> tuple[dict, dict]:
    from scale_nav.student_client import StudentClient
    from scale_nav.waypoint_client import WaypointClient
    from scripts.evaluate_full import service_health

    clients, bindings = {}, {}
    for direct, specs in [(False, args.policy), (True, args.direct)]:
        for spec in specs:
            name, port = spec.split("=")
            if name in clients or not 1 <= int(port) <= 65535:
                raise ValueError(f"Duplicate policy or invalid port {spec}")
            url = f"http://127.0.0.1:{int(port)}"
            if direct:
                client = StudentClient(url)
            else:
                client = WaypointClient(url, "tof")
                client.band = True
            bindings[name] = _binding(name, service_health(name, client), direct)
            clients[name] = client
    return clients, bindings


def panel(benchmark: dict, cases: bytes | None) -> dict:
    """Freeze raw annotations before upstream merges the near and object modes."""
    originals = {(t["scene_id"], t["episode_id"]): t for t in benchmark["episodes"]}
    if cases is None:
        if len(originals) != 157 or len({s for s, _ in originals}) != 45:
            raise ValueError("Expected all 157 HabitatGS-LN tasks in 45 scenes")
        chosen = [{"scene": s, "episode": e, "id": f"{s}-{e}"} for s, e in sorted(originals)]
    else:
        chosen = json.loads(cases)
    tasks = {}
    for c in chosen:
        key = c["id"]
        if not re.fullmatch(r"[A-Za-z0-9][\w.-]*", key) or key in tasks:
            raise ValueError(f"Duplicate or invalid case ID {key}")
        raw = originals[c["scene"], c["episode"]].copy()
        if cases is not None:
            pos, quat = np.asarray(c["start_xyz"]), np.asarray(c["start_quat_wxyz"])
            if (
                pos.shape != (3,)
                or not np.isfinite(pos).all()
                or not np.isclose(pos[1], raw["start_xyz"][1], atol=1e-4)
                or quat.shape != (4,)
                or not np.isclose(np.linalg.norm(quat), 1, atol=1e-4)
            ):
                raise ValueError(f"Invalid floor pose {key}")
            raw.update(episode_id=key, start_xyz=pos.tolist(), start_quat_wxyz=quat.tolist())
        tasks[key] = dict(raw, source_episode=c["episode"])
    if not tasks:
        raise ValueError("Empty case list")
    digest = "benchmark" if cases is None else hashlib.sha256(cases).hexdigest()
    return dict(upstream=UPSTREAM, cases=digest, tasks=tasks, **SETTINGS)


class _CameraLog:
    """Record the actual RGB inputs without modifying the simulator or policy."""

    def __init__(self, camera: Any) -> None:
        self.camera = camera
        self.hashes: list[str] = []

    def rgb(self, *args: Any) -> np.ndarray:
        frame = self.camera.rgb(*args)
        self.hashes.append(hashlib.sha256(frame.tobytes()).hexdigest())
        return frame


def _run(args: argparse.Namespace) -> None:
    from scale_nav.clearance import ClearanceSensor
    from scale_nav.data import load_benchmark
    from scripts import evaluate_full as ev
    from scripts.fly_detours import path_metrics, prepare

    bench = load_benchmark(args.nav / "refs/ScaleNav")
    protocol = panel(bench, None if args.standard else args.cases.read_bytes())
    tasks = protocol["tasks"]
    selected = sorted({t["scene_id"] for t in tasks.values()})[args.shard :: args.shards]
    if not selected:
        raise ValueError("Empty scene shard")
    index = {ev.key(t): key for key, t in tasks.items() if t["scene_id"] in selected}
    batch = [
        {k: v for k, v in tasks[key].items() if k != "source_episode"} for key in index.values()
    ]
    clients, meta = _clients(args)
    if args.calibration:
        audit = json.loads(args.calibration.read_bytes())
        if args.policy or audit["split"] != "val" or not 0 < audit["threshold"] < 1:
            raise ValueError("Expected a validation calibration for Tiny alone")
        for name, client in clients.items():
            if meta[name]["checkpoint_sha256"] != audit["sha256"][name]:
                raise ValueError("Mismatched calibration")
            client.threshold = audit["threshold"]
        protocol["stop_threshold"] = audit["threshold"]
        protocol["calibration_sha256"] = hashlib.sha256(args.calibration.read_bytes()).hexdigest()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    _publish(out / "panel.json", protocol)
    for name, info in meta.items():
        _publish(out / f"config-{name}.json", {"policy": name, "binding": info})
    ready = prepare(bench, batch, args.nav)
    if sorted(map(ev.key, ready)) != sorted(index):
        raise ValueError("Incomplete or duplicated tasks")
    flight = None
    for scene, group in groupby(ready, key=lambda t: t["scene_id"]):
        camera = mesh = rig = None
        for t in group:
            key = index[ev.key(t)]
            raw = tasks[key]
            for name, client in clients.items():
                path = out / f"{key}__{name}.json"
                binding = meta[name]
                expected = dict(
                    binding=binding,
                    cases_sha256=protocol["cases"],
                    case_id=key,
                    instruction=raw["instruction"],
                    source_episode=raw["source_episode"],
                    target_mode=raw["target_mode"],
                    target_label=raw["target_label"],
                )
                if path.exists():
                    row = json.loads(path.read_bytes())
                    if any(row.get(k) != v for k, v in expected.items()):
                        raise ValueError(f"Resume mismatch at {path}")
                else:
                    if camera is None:
                        camera, mesh = ev.load_scene(args.nav / "data/interior", scene)
                        if flight is None:
                            flight = ev.make_flight()
                    if not binding["direct"] and rig is None:
                        rig = ClearanceSensor(mesh)
                    sensor = None if binding["direct"] else rig
                    log = _CameraLog(camera)
                    start = perf_counter()
                    row = ev.run_one(
                        t, name, client, log, mesh, flight, SETTINGS["max_steps"], None, sensor
                    )
                    row["wall_s"] = perf_counter() - start
                    if row["instruction"] != expected["instruction"]:
                        raise ValueError("Changed instruction")
                    row.update(
                        expected, rgb_sha256=log.hashes, shard=args.shard, shards=args.shards
                    )
                    if sensor is not None:
                        row["detour"] = path_metrics(mesh, row)
                    del log
                ev.check_row(row, (*ev.key(t), name), protocol)
                if len(row["rgb_sha256"]) != row["steps"] + 1:
                    raise ValueError(f"Camera timeline mismatch at {path}")
                if not path.exists():
                    _publish(path, row)
                print(key, name, row["termination"], row["metrics"]["success"], flush=True)
        del rig, mesh, camera


def main() -> None:
    """Run standard episodes or custom starts using paired loopback clients."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nav", type=Path, default=Path("/nav"))
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cases", type=Path)
    mode.add_argument("--standard", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--policy", nargs="+", action="extend", default=[], metavar="NAME=PORT")
    p.add_argument("--direct", nargs="+", action="extend", default=[], metavar="NAME=PORT")
    p.add_argument("--calibration", type=Path, help="Tiny-only validation STOP selection")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    args = p.parse_args()
    if not 0 <= args.shard < args.shards or not (args.policy or args.direct):
        p.error("Need one or more services and 0 <= shard < shards")
    _run(args)


if __name__ == "__main__":
    main()
