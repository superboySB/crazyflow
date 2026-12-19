"""Action-conditioned ToF pairs and oracle YOPO costs from training meshes only."""

import argparse
import json
import math
from pathlib import Path

import torch

from scale_nav.tof_foundation import motions
from scripts.tof_raycast import Rooms
from scripts.train_tof_foundation import rotate, track
from scripts.train_tof_policy import unit


def body_to_xz(xy, yaw):
    return rotate(xy, -yaw)


def xz_to_body(xz, yaw):
    return rotate(xz, yaw)


def xz(poses):
    return torch.stack((poses[:, 0], -poses[:, 1]), 1)


def forecast(base, previous):
    """Five-step, 4 Hz candidate sweeps in the current body frame."""
    a = motions(base)
    u = a[..., :2]
    yaw = a[..., 2]
    v = rotate(previous[:, :2], -previous[:, 2])[:, None]
    u1, u2, u3 = [rotate(u, yaw * k) for k in (1.0, 1.8, 2.4)]
    first = 0.29 * u + 0.74 * v
    second = 1.24 * u + 0.29 * u1 + 0.71 * v
    third = 1.26 * u + 1.24 * u1 + 0.29 * u2 + 0.43 * v
    fourth = 1.0 * u + 1.26 * u1 + 1.24 * u2 + 0.29 * u3 + 0.50 * v
    fifth = fourth + u3
    return torch.stack((first, second, third, fourth, fifth), dim=-2)


def trajectory_cost(point, base, previous, paths, clearance, margin):
    """Short-horizon swept clearance, task progress and control effort."""
    options = motions(base)
    d1 = clearance[:, :, 0]
    d2 = clearance[:, :, 1]
    d5 = clearance[:, :, 2:].amin(-1)
    hazard = 12.0 * (d1 < 0) + 8.0 * (d2 < 0) + 4.0 * (d5 < 0)
    danger = (
        5.0 * ((margin - d2) / 0.12).clamp(0, 2).square()
        + 2.0 * ((margin + 0.035 - d5) / 0.14).clamp(0, 2).square()
    )
    progress = point.norm(dim=-1, keepdim=True) - (point[:, None] - paths[:, :, -1]).norm(dim=-1)
    effort = 1.35 * (options - previous[:, None]).square().sum(-1) + 2.7 * (
        options - base[:, None]
    ).square().sum(-1)
    costs = hazard + danger + effort - 3.2 * progress
    costs[:, 0] -= 0.16
    return costs


def sample(rooms, batch, gen):
    dev = rooms.device

    def rand(*shape):
        return torch.rand(batch, *shape, device=dev, generator=gen)

    idx = torch.randint(len(rooms.poses), (batch,), device=dev, generator=gen)
    ids = rooms.ids[idx]
    p = rooms.poses[idx]
    pos = xz(p)
    shift = (rand(2) - 0.5) * (rand(1) * 2.0 + 0.4)
    start = pos + shift
    start = torch.where((rooms.sdf(ids, start) > 0.015)[:, None], start, pos)
    yaw = p[:, 3] + (rand() - 0.5) * 2.0 * math.pi
    # Give most samples a nearby forward obstruction, with uncluttered negatives.
    bearings = torch.arange(16, device=dev) * (math.pi / 8)
    look = (
        start[:, None, :]
        + unit(bearings)[None]
        * torch.tensor([0.35, 0.55, 0.75, 1.0], device=dev)[(rand() * 4).long()][:, None, None]
    )
    d = rooms.sdf(ids, look)
    idx2 = ((d > 0.0).float() * 0.75 + d.clamp(-0.1, 0.2) + rand(16) * 0.8).argmin(1)
    yaw = torch.where(rand() < 0.62, -bearings[idx2] + (rand() - 0.5) * 0.9, yaw)
    point = unit((rand() - 0.5) * torch.where(rand() < 0.85, 1.2, 3.2)) * (0.5 + 4.5 * rand(1))
    base = track(point)
    options = motions(base)
    prev_idx = (rand() * options.size(1)).long()
    rows = torch.arange(batch, device=dev)
    previous = torch.where(rand(1) < 0.40, options[rows, prev_idx], base)
    previous = previous + (rand(3) - 0.5) * 0.036
    previous = torch.where(rand(1) < 0.17, 0.0, previous)
    paths = forecast(base, previous)
    offsets = body_to_xz(paths, yaw[:, None, None])
    # Three clearance samples per segment to capture thin corners.
    p0 = torch.cat([torch.zeros_like(offsets[:, :, :1]), offsets[:, :, :-1]], 2)
    line = torch.lerp(
        p0[:, :, :, None],
        offsets[:, :, :, None],
        torch.arange(1, 4, device=dev, dtype=torch.float32)[None, None, None, :, None] / 3,
    )
    clearance = rooms.sdf(ids, start[:, None, None, None] + line).amin(-1)
    labels = trajectory_cost(point, base, previous, paths, clearance, 0.085)
    choice = torch.where(rand() < 0.55, labels.argmin(1), (rand() * options.size(1)).long())
    issued = options[rows, choice]
    delta = offsets[rows, choice, 0]
    after = start + delta
    # Reject passages whose first command intersects a boundary.
    valid = (clearance[rows, choice, 0] > 0.02) & (rooms.sdf(ids, start) > 0.02)
    state = torch.stack([start[:, 0], -start[:, 1], p[:, 2], yaw], 1)
    following = torch.stack([after[:, 0], -after[:, 1], p[:, 2], yaw - issued[:, 2]], 1)
    observation = rooms.ranges(ids, state)
    future = rooms.ranges(ids, following)
    return {
        "ranges": observation,
        "future": future,
        "point": point,
        "previous": previous,
        "issued": issued,
        "clearance": clearance,
        "valid": valid,
        "scene": ids,
    }


def generate(args):
    manifest = json.loads((args.rooms / "manifest.json").read_text())
    if set(manifest["train"]) & set(manifest["dev"]):
        raise ValueError("Room overlap")
    dev = "cuda"
    for subset, count in [("dev", args.dev), ("train", args.count)]:
        names = manifest[subset]
        rooms = Rooms(args.rooms, names, dev)
        gen = torch.Generator(device=dev).manual_seed(812 if subset == "dev" else 813)
        out = args.output / subset
        out.mkdir(parents=True, exist_ok=True)
        for k in range(count):
            parts = [sample(rooms, args.batch, gen) for _ in range(args.rounds)]
            block = {key: torch.cat([p[key] for p in parts]).cpu() for key in parts[0]}
            torch.save(block, out / f"part-{k:03d}.pt")
            print(
                subset,
                k,
                "valid",
                float(block["valid"].float().mean()),
                "base_clearance_m",
                float(block["clearance"][:, 0].amin(-1).mean()),
                flush=True,
            )
        (out / "metadata.json").write_text(
            json.dumps(
                {"names": names, "count": count, "samples": count * args.rounds * args.batch},
                indent=2,
            )
            + "\n"
        )
        del rooms


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rooms", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--rounds", type=int, default=32)
    p.add_argument("--count", type=int, default=32)
    p.add_argument("--dev", type=int, default=1)
    generate(p.parse_args())
