"""Obstacle and progress audit on perturbed starts from inner development rooms."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from scale_nav.tof_foundation import FORMAT as FOUNDATION
from scale_nav.tof_foundation import FoundationNet
from scale_nav.tof_guard import FORMAT as GUARD
from scale_nav.tof_guard import GuardNet
from scale_nav.tof_transition import FORMAT, ToFTransitionNet
from scripts.tof_pairs import body_to_xz, xz, xz_to_body
from scripts.tof_raycast import Rooms
from scripts.train_tof_foundation import IMPULSES, track


@torch.inference_mode()
def rollout_room(rooms, net, replicas=24, seed=20261220, steps=100, groups=1):
    device = rooms.device
    origins, goals = rooms.endpoints.unbind(1)
    index = torch.arange(len(origins), device=device).repeat_interleave(replicas)
    index = index.repeat(groups)
    ids = rooms.goal_ids[index]
    gen = torch.Generator(device=device).manual_seed(seed)

    def rand(k):
        return torch.rand(len(index) // groups, k, generator=gen, device=device).repeat(groups, 1)

    # Perturb initial pose and yaw, leaving the physical target unchanged.
    start = xz(origins)[index]
    trial = start + (rand(2) - 0.5) * 0.7
    places = (rooms.sdf(ids, trial) > 0.09) & (index.new_tensor(range(len(index))) % replicas != 0)
    pos = torch.where(places[:, None], trial, start)
    target = xz(goals)[index]
    yaw = origins[index, 3] + (rand(1)[:, 0] - 0.5) * 0.8
    height = origins[index, 2]
    starting = (target - pos).norm(dim=-1)
    # Nominal impulse response for the 4 Hz motion, with small random variation.
    lo, hi = torch.tensor(IMPULSES, device=device)
    response = lo + (hi - lo) * rand(1)
    response = response / response.sum(1, keepdim=True)
    history = torch.zeros(len(index), len(lo), 2, device=device)
    previous = torch.zeros(len(index), 3, device=device)
    tau = torch.arange(1, 9, device=device)[None, :, None] / 8
    along = (
        pos[:, None]
        + (target - pos)[:, None] * torch.linspace(0, 1, 200, device=device)[None, :, None]
    )
    blocked = rooms.sdf(ids, along).amin(1) < 0
    hit = torch.zeros(len(index), device=device, dtype=torch.bool)
    success = starting <= 0.75
    active_count = hit.long()
    changes = hit.long()
    distance = torch.zeros_like(starting)
    for _ in range(steps):
        active = ~(hit | success)
        point = xz_to_body(target - pos, yaw)
        base = track(point)
        obs = torch.stack((pos[:, 0], -pos[:, 1], height, yaw), 1)
        if net is None:
            action = base
        else:
            ranges = rooms.ranges(ids, obs).float() * 0.02
            action = net.command(ranges, point, base, previous)
        changes += active & ((action - base).abs().amax(1) > 1e-5)
        history = torch.cat((body_to_xz(action[:, :2], yaw)[:, None], history[:, :-1]), 1)
        delta = (response[:, :, None] * history).sum(1)
        collision = rooms.sdf(ids, pos[:, None] + tau * delta[:, None]).amin(1) < 0
        hit |= active & collision
        active_count += active
        moved = active & ~hit
        pos += moved[:, None] * delta
        distance += moved * delta.norm(dim=-1)
        success |= moved & ((pos - target).norm(dim=-1) <= 0.75)
        yaw -= action[:, 2]
        previous = action
    efficiency = success * ((starting - 0.75) / distance.clamp_min(0.01)).clamp(0, 1)

    if groups > 1:
        return (
            torch.stack((success, hit, ~(hit | success), efficiency), dim=-1)
            .reshape(groups, -1, 4)
            .mean(1)
            .cpu()
            .tolist()
        )

    def counts(mask):
        return {
            "n": int(mask.sum()),
            "reached": int((mask & success).sum()),
            "collision": int((mask & hit).sum()),
            "timeout": int((mask & ~(hit | success)).sum()),
        }

    return {
        "all": counts(torch.ones_like(blocked)),
        "blocked": counts(blocked),
        "clear": counts(~blocked),
        "efficiency": float(efficiency.mean()),
        "change_rate": float(changes.sum() / active_count.sum()),
        "seed": seed,
        "replicas": replicas,
        "episodes": len(origins),
        "scenes": len(rooms.names),
        "mean_steps": float(active_count.float().mean()),
        "score": float(
            (
                success.float()
                + 0.3 * efficiency
                - 0.4 * hit.float()
                - 0.12 * changes / active_count.clamp_min(1)
            ).mean()
        ),
    }


def policy(path, dev):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    net = {FOUNDATION: FoundationNet, FORMAT: ToFTransitionNet, GUARD: GuardNet}[ckpt["format"]]()
    if ckpt["format"] in (FORMAT, GUARD):
        net.load_checkpoint(ckpt)
    else:
        net.load_state_dict(ckpt["model"])
    return net.to(dev).eval()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rooms", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--policies", nargs="+", required=True)
    p.add_argument("--replicas", type=int, default=24)
    args = p.parse_args()
    names = json.loads((args.rooms / "manifest.json").read_text())["dev"]
    rooms = Rooms(args.rooms, names)
    results = {}
    for spec in args.policies:
        name, checkpoint = spec.split("=", 1)
        path = Path(checkpoint)
        net = None if checkpoint == "direct" else policy(path, rooms.device)
        row = rollout_room(rooms, net, args.replicas)
        row["sha256"] = None if net is None else hashlib.sha256(path.read_bytes()).hexdigest()
        print(name, row, flush=True)
        results[name] = row
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
