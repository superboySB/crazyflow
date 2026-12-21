"""Sample fully branched ToF and dynamics labels for training or a separate development diagnostic."""

import argparse
import hashlib
import json
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np
import torch

from scale_nav.navmesh import NavMesh
from scale_nav.tof_foundation import motions
from scripts.probe_tof_rooms import policy
from scripts.sweep_tof_recovery import generate
from scripts.tof_pairs import xz, xz_to_body
from scripts.train_tof_foundation import track


@torch.inference_mode()
def collect(args):
    manifest = json.loads((args.rooms / "manifest.json").read_text())
    models = []
    for path in args.checkpoints:
        cfg = torch.load(path, weights_only=True, map_location="cpu")["config"]
        if cfg["train"]["names"] != manifest["train"] or set(manifest["dev"]) & set(
            manifest["train"]
        ):
            raise ValueError("Behavior policy has incompatible training rooms")
        models.append(policy(path, "cuda"))
    if args.dev_probe:
        rooms = generate(args, "dev", 20391121)
    else:
        rooms = generate(args, "train", 20381113)
    dev, ids = rooms.device, rooms.goal_ids
    n = len(ids)
    floor = torch.tensor(
        [NavMesh(args.meshes / f"{name}.navmesh").floor_y for name in rooms.names],
        device=dev,
        dtype=torch.float32,
    )[ids]
    pose, end = rooms.endpoints.unbind(1)
    goal = xz(end)
    start = pose.clone()
    start[:, 2] -= floor
    rng = torch.Generator(device=dev).manual_seed(8556)

    def rand():
        return torch.rand(n, device=dev, generator=rng)

    group = rand()
    previous = torch.zeros(n, 3, device=dev)
    active = torch.ones(n, device=dev, dtype=torch.bool)
    blocks = []
    index = torch.arange(n, device=dev)
    print("flight episodes", n, flush=True)
    with Client(str(args.socket), family="AF_UNIX") as worker:
        worker.send_bytes(start.cpu().numpy().astype("<f4").tobytes())
        for step in range(args.steps):
            point = xz_to_body(goal - xz(pose), pose[:, 3])
            base = track(point)
            ranges = rooms.ranges(ids, pose)
            actions = motions(base)
            policies = [net.command(ranges.float() * 0.02, point, base, previous) for net in models]
            action = torch.where((group < 0.50)[:, None], *policies)
            action = torch.where((group < 0.10)[:, None], base, action)
            explore = actions[index, (rand() * 11).long()]
            action = torch.where(((group < 0.9) & (rand() < 0.10))[:, None], explore, action)
            action[~active] = 0
            requests = torch.cat((actions, action[:, None]), dim=1)
            requests[~active] = 0
            worker.send_bytes(requests.cpu().numpy().astype("<f4").tobytes())
            raw = worker.recv_bytes()
            xyz = np.frombuffer(raw, dtype="<f4").reshape(n, 12, 5, 5, 4)
            trace = torch.as_tensor(xyz.copy(), device=dev)
            trace[..., 2] += floor[:, None, None, None]
            pos = trace[..., :2] * pose.new_tensor([1.0, -1.0])
            swept = rooms.sdf(ids, pos).amin(-1)
            endpoints = pos[:, :11, :, -1]
            paths = xz_to_body(endpoints - xz(pose)[:, None, None], pose[:, None, None, 3])
            future = rooms.ranges(
                ids.repeat_interleave(11), trace[:, :11, 0, -1].reshape(-1, 4)
            ).view(n, 11, 4, 8, 8)
            block = {
                "scene": ids,
                "ranges": ranges,
                "future": future,
                "point": point,
                "previous": previous,
                "paths": paths,
                "clearance": swept[:, :11],
            }
            blocks.append({key: arr[active] for key, arr in block.items()})
            pose = trace[:, -1, 0, -1].clone()
            previous = action
            active &= (swept[:, -1, 0] > 0) & ((goal - xz(pose)).norm(dim=-1) > 0.75)
            if step % 10 == 0:
                print(step, int(active.sum()), flush=True)
        worker.send_bytes(b"")
    data = {key: torch.cat([b[key] for b in blocks]).cpu() for key in blocks[0]}
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    torch.save(data, out / "part-000.pt")
    stats = {
        "samples": len(data["ranges"]),
        "count": 1,
        "names": rooms.names,
        "episodes": n,
        "steps": args.steps,
        "pairs": args.pairs,
        "invalid": int((data["clearance"][:, :, 0] <= 0).sum()),
        "behavior_sha256": [hashlib.sha256(p.read_bytes()).hexdigest() for p in args.checkpoints],
    }
    (out / "metadata.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("rooms", "meshes", "output", "socket"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, nargs=2, required=True)
    parser.add_argument("--pairs", type=int, default=72)
    parser.add_argument("--steps", type=int, default=72)
    parser.add_argument("--dev-probe", action="store_true")
    collect(parser.parse_args())
