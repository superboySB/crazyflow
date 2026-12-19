"""Collect actual 500 Hz command transitions in training scenes, with offline cost labels."""

import argparse
import json
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np
import torch

from scale_nav.navmesh import NavMesh
from scale_nav.tof_foundation import motions
from scripts.probe_tof_rooms import policy
from scripts.sweep_tof_recovery import generate
from scripts.tof_pairs import body_to_xz, forecast, xz, xz_to_body
from scripts.train_tof_foundation import track


def clearance(rooms, ids, pose, base, previous):
    # Five-step action counterfactuals are only used for expert ranking.
    offsets = body_to_xz(forecast(base, previous), pose[:, None, None, 3])
    p0 = torch.cat([torch.zeros_like(offsets[:, :, :1]), offsets[:, :, :-1]], 2)
    steps = torch.arange(1, 4, device=ids.device, dtype=pose.dtype) / 3
    line = torch.lerp(p0[:, :, :, None], offsets[:, :, :, None], steps[None, None, None, :, None])
    return rooms.sdf(ids, xz(pose)[:, None, None, None] + line).amin(-1)


@torch.inference_mode()
def collect(args):
    if not 1 <= args.steps <= 100 or args.pairs < 1:
        raise ValueError("Use 1 to 100 flight intervals and at least one pair per class")
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    manifest = json.loads((args.rooms / "manifest.json").read_text())
    if manifest["train"] != state["config"]["train"]["names"] or set(manifest["dev"]) & set(
        manifest["train"]
    ):
        raise ValueError("Inconsistent fitting scenes")
    rooms = generate(args, "train", 20320814)
    net = policy(args.checkpoint, "cuda")
    ids = rooms.goal_ids
    dev = rooms.device
    floor = torch.tensor(
        [NavMesh(args.meshes / f"{n}.navmesh").floor_y for n in rooms.names],
        device=dev,
        dtype=torch.float32,
    )[ids]
    pose, end = rooms.endpoints.unbind(1)
    goal = xz(end)
    start = pose.clone()
    start[:, 2] -= floor
    gen = torch.Generator(device=dev).manual_seed(1003)

    def rand():
        return torch.rand(len(ids), device=dev, generator=gen)

    # Mix baseline trajectories, exploratory perturbations and obstacle-blind probes.
    group = rand()
    prev = torch.zeros(len(ids), 3, device=dev)
    active = torch.ones(len(ids), device=dev, dtype=torch.bool)
    ranges = rooms.ranges(ids, pose)
    blocks = []
    print("flight episodes", len(ids), flush=True)
    with Client(str(args.socket), family="AF_UNIX") as worker:
        worker.send_bytes(start.cpu().numpy().astype("<f4").tobytes())
        for step in range(args.steps):
            point = xz_to_body(goal - xz(pose), pose[:, 3])
            base = track(point)
            action = net.command(ranges.float() * 0.02, point, base, prev)
            action = torch.where((group < 0.15)[:, None], base, action)
            idx = (rand() * 11).long()
            explore = motions(base)[torch.arange(len(ids), device=dev), idx]
            action = torch.where(((group > 0.55) & (rand() < 0.18))[:, None], explore, action)
            action[~active] = 0
            worker.send_bytes(action.cpu().numpy().astype("<f4").tobytes())
            costs = clearance(rooms, ids, pose, base, prev)
            trace = np.frombuffer(worker.recv_bytes(), dtype="<f4").reshape(len(ids), 125, 4)
            span = torch.as_tensor(trace.copy(), device=dev)
            swept = rooms.sdf(ids, span[:, :, :2] * pose.new_tensor([1.0, -1.0])).amin(1)
            after = span[:, -1].clone()
            after[:, 2] += floor
            future = rooms.ranges(ids, after)
            valid = swept > 0
            block = {
                "scene": ids,
                "ranges": ranges,
                "future": future,
                "point": point,
                "previous": prev,
                "issued": action,
                "clearance": costs,
                "valid": valid,
                "swept": swept,
            }
            blocks.append({key: arr[active] for key, arr in block.items()})
            active &= valid & ((goal - xz(after)).norm(dim=-1) > 0.75)
            pose, ranges, prev = after, future, action
            if step % 10 == 0:
                print(step, int(active.sum()), flush=True)
        if args.steps < 100:
            worker.send_bytes(b"")
    pairs = {k: torch.cat([b[k] for b in blocks]).cpu() for k in blocks[0]}
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    torch.save(pairs, out / "part-000.pt")
    stats = {
        "samples": len(pairs["ranges"]),
        "count": 1,
        "names": rooms.names,
        "episodes": len(ids),
        "collision": int((~pairs["valid"]).sum()),
    }
    (out / "metadata.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("rooms", "meshes", "checkpoint", "output", "socket"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--pairs", type=int, default=160)
    p.add_argument("--steps", type=int, default=72)
    collect(p.parse_args())
