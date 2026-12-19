"""Compare frozen controllers on random routes with exact Crazyflow/Detour sweeps."""

import argparse
import hashlib
import json
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np
import shapely as sh
import torch

from scale_nav.navmesh import NavMesh
from scripts.probe_tof_rooms import policy
from scripts.tof_pairs import xz, xz_to_body
from scripts.tof_raycast import Rooms
from scripts.train_tof_foundation import track


@torch.inference_mode()
def run(args):
    manifest = json.loads((args.rooms / "manifest.json").read_text())
    resample = args.resample is not None
    if args.dev and not resample:
        raise ValueError("Development rooms need separate random targets")
    names = manifest["dev" if args.dev else "names"]
    if args.dev and (len(names) != 10 or set(names) & set(manifest["train"])):
        raise ValueError("Expected disjoint inner development rooms")
    count = args.pairs if resample else manifest["pairs_per_class"]
    if count <= 0:
        raise ValueError("Expected at least one endpoint per group")
    meshes = [NavMesh(args.meshes / f"{name}.navmesh") for name in names]
    rooms = Rooms(args.rooms, names)
    dev = rooms.device
    if resample:
        from scripts.tof_holdout import make_pairs

        pairs = np.concatenate(
            [
                make_pairs(mesh.area, mesh.floor_y, args.resample + i, count)
                for i, mesh in enumerate(meshes)
            ]
        )
        rooms.endpoints = torch.as_tensor(pairs, device=dev)
        rooms.goal_ids = torch.arange(len(names), device=dev).repeat_interleave(2 * count)
        manifest = {
            "names": names,
            "pairs_per_class": count,
            "seed": args.resample,
            "dev": args.dev,
            "routes_sha256": hashlib.sha256(pairs.astype("<f4").tobytes()).hexdigest(),
        }
    policies = {}
    hashes = {}
    for spec in args.policies:
        name, source = spec.split("=", 1)
        path = Path(source)
        if name in policies:
            raise ValueError("Duplicate policy id")
        policies[name] = None if source == "direct" else policy(path, dev)
        hashes[name] = None if source == "direct" else hashlib.sha256(path.read_bytes()).hexdigest()
    repeats = len(policies)
    n = len(rooms.goal_ids)
    if n != len(names) * 2 * count:
        raise ValueError("Missing randomized routes")
    ids = rooms.goal_ids.repeat(repeats)
    origins, goals = rooms.endpoints.unbind(1)
    pose = origins.repeat(repeats, 1)
    target = xz(goals).repeat(repeats, 1)
    floor = torch.tensor([m.floor_y for m in meshes], device=dev, dtype=torch.float32)[ids]
    xyz = pose.clone()
    xyz[:, 2] -= floor
    success = np.zeros(len(ids), bool)
    hit = success.copy()
    steps = np.zeros(len(ids), np.int32)
    previous = torch.zeros(len(ids), 3, device=dev)
    corridor = np.stack([xz(origins).cpu().numpy(), xz(goals).cpu().numpy()], axis=1)
    areas = np.array([m.area for m in meshes])[ids.cpu().numpy()]
    blocked = ~sh.covers(areas[:n], sh.linestrings(corridor))
    if not np.array_equal(blocked, np.tile(np.repeat([False, True], count), len(names))):
        raise ValueError("Start or target rounding changed route type")
    print("paired tasks", n, "policies", list(policies), flush=True)
    with Client(str(args.socket), family="AF_UNIX") as worker:
        worker.send_bytes(xyz.cpu().numpy().astype("<f4").tobytes())
        for t in range(100):
            active = ~(success | hit)
            if not active.any():
                worker.send_bytes(b"")
                break
            point = xz_to_body(target - xz(pose), pose[:, 3])
            base = track(point)
            obs = rooms.ranges(ids, pose).float() * 0.02
            commands = []
            for j, net in enumerate(policies.values()):
                b = slice(j * n, (j + 1) * n)
                commands.append(
                    base[b] if net is None else net.command(obs[b], point[b], base[b], previous[b])
                )
            u = torch.cat(commands)
            if (
                not torch.isfinite(u).all()
                or (u.abs() > u.new_tensor([0.18001, 0.06501, 0.26001])).any()
            ):
                raise ValueError("Invalid control command")
            u[~active] = 0.0
            worker.send_bytes(u.cpu().numpy().astype("<f4").tobytes())
            raw = worker.recv_bytes()
            trace = np.frombuffer(raw, dtype="<f4").reshape(len(ids), 125, 4)
            end = torch.as_tensor(trace[:, -1].copy(), device=dev)
            start = xz(pose).cpu().numpy()
            polyline = np.concatenate(
                [start[active, None], trace[active, :, :2] * [1.0, -1.0]], axis=1
            )
            covered = sh.covers(areas[active], sh.linestrings(polyline))
            steps += active
            hit[active] = ~covered
            pose = end
            pose[:, 2] += floor
            success |= active & ~hit & ((target - xz(pose)).norm(dim=-1) <= 0.75).cpu().numpy()
            previous = u
            if t % 10 == 0:
                print(t, int(active.sum()), int(success.sum()), int(hit.sum()), flush=True)
    results = {}
    rows = []
    for j, key in enumerate(policies):
        a = slice(j * n, (j + 1) * n)
        s, h, ns = success[a], hit[a], steps[a]

        def stats(mask, s=s, h=h, ns=ns):
            return {
                "n": int(mask.sum()),
                "reached": int(s[mask].sum()),
                "collisions": int(h[mask].sum()),
                "timeouts": int((~(s | h))[mask].sum()),
                "mean_steps": float(ns[mask].mean()),
            }

        results[key] = {
            "all": stats(np.ones_like(s)),
            "clear": stats(~blocked),
            "blocked": stats(blocked),
            "sha256": hashes[key],
        }
        print(key, results[key], flush=True)
        for i in range(n):
            rows.append(
                {
                    "scene": names[i // (2 * count)],
                    "id": i % (2 * count),
                    "policy": key,
                    "blocked": bool(blocked[i]),
                    "reached": bool(s[i]),
                    "collision": bool(h[i]),
                    "steps": int(ns[i]),
                }
            )
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    (output / "rooms.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (output / "summary.json").write_text(
        json.dumps({"trials": results, "manifest": manifest}, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("rooms", "meshes", "socket", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--policies", nargs="+", required=True)
    p.add_argument(
        "--dev", action="store_true", help="Use only the inner training development split"
    )
    p.add_argument("--resample", type=int, help="Use fresh routes with this starting seed")
    p.add_argument(
        "--pairs", type=int, default=32, help="Number of resampled pairs per class per room"
    )
    run(p.parse_args())
