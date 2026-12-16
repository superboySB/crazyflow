"""Train and select a four-view local planner in procedural indoor scenes only."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from scale_nav.tof import BODY_RAYS
from scale_nav.tof_foundation import FORMAT, FoundationNet, motions
from scripts.train_tof_policy import clearance, unit

# Measured 250 ms impulse coefficients in the fixed-height CF21B simulation.
# Validation randomizes between the 6 and 14 cm impulse responses.
IMPULSES = (
    (0.304, 0.942, -0.024, -0.323, 0.055, 0.104, -0.034, -0.024),
    (0.281, 0.969, 0.066, -0.332, 0.021, 0.111, -0.031, -0.038),
)
RADIUS = 0.10


def rotate(xy, theta):
    x, y = xy.unbind(-1)
    c, s = theta.cos(), theta.sin()
    return torch.stack((x * c - y * s, y * c + x * s), dim=-1)


def track(point):
    """Vectorized version of the high-level service's obstacle-blind tracker."""
    x, y = point.unbind(-1)
    angle = torch.atan2(y, x.clamp_min(0.02))
    speed = (0.30 * point.norm(dim=-1)).clamp_max(0.14)
    return torch.stack(
        (
            speed * angle.cos().clamp_min(0),
            (0.55 * speed * angle.sin()).clamp(-0.05, 0.05),
            (0.58 * angle).clamp(-0.23, 0.23),
        ),
        dim=1,
    )


class Simulator:
    """Random indoor walls and furniture. All hidden geometry stays in this script."""

    def __init__(self, batch, device, seed):
        self.batch = batch
        self.device = device
        self.rng = torch.Generator(device=device).manual_seed(seed)
        rays = torch.tensor(BODY_RAYS, device=device)
        rays[..., 1].neg_()
        self.flat = F.normalize(rays[:, 4, :, :2], dim=-1).reshape(32, 2)
        self.cose = rays[..., :2].norm(dim=-1)
        self.tane = rays[..., 2] / self.cose
        self.axes = torch.arange(4, device=device) * math.pi / 2

    def rand(self, *shape):
        return torch.rand(self.batch, *shape, device=self.device, generator=self.rng)

    def surfaces(self, posts):
        # Per-surface offset between the nominal physical radius and the
        # independent walkable boundary. Never applied twice during scoring.
        wall_offset = 0.05 + self.rand(4) * 0.16
        post_offset = 0.045 + self.rand(posts) * 0.15
        # Partial-height objects occupy a subset of the sensor rows.
        tops = torch.where(self.rand(posts) < 0.34, -0.23 + self.rand(posts) * 0.38, 1.25)
        floor = 0.7 + self.rand(1, 1, 1) * 0.8
        return wall_offset, post_offset, tops, floor

    def observe(self, scene, surfaces):
        normals, walls, centers, radii = scene
        wall_offset, post_offset, tops, floor = surfaces
        projection = self.flat @ normals.transpose(1, 2)
        wall_range = ((walls + wall_offset)[:, None] / projection.clamp_min(0.001)).amin(-1)
        along = self.flat @ centers.transpose(1, 2)
        sizes = (radii - post_offset).clamp_min(0.02)
        discr = along.square() + sizes[:, None].square() - centers.square().sum(-1)[:, None]
        hits = torch.where((discr > 0) & (along > 0), along - discr.clamp_min(0).sqrt(), 5.0)
        # Keep the nearest visible cylindrical surfaces in each row.
        hits = hits.view(self.batch, 4, 1, 8, -1).clamp_min(0.02)
        visible = hits * self.tane[..., None] <= tops[:, None, None, None, :]
        horizontal = torch.minimum(
            wall_range.view(self.batch, 4, 1, 8), torch.where(visible, hits, 5.0).amin(-1)
        )
        depth = torch.minimum(
            horizontal / self.cose, floor / (-self.cose * self.tane).clamp_min(0.001)
        )
        # 4 cm voxels, 2 cm ray increment, isolated and correlated missing returns.
        noise = self.rand(4, 8, 8)
        depth += (self.rand(4, 1, 8) - 0.5) * 0.042 + (noise - 0.5) * 0.028
        depth = torch.where((noise < 0.065) | (self.rand(4, 1, 8) < 0.027), 4.0, depth)
        depth = torch.where(noise > 0.997, 0.08 + 1.0 * self.rand(4, 8, 8), depth)
        return (depth * 50).round().clamp(1, 200) * 0.02

    def sample(self, posts=4):
        rand = self.rand
        bearing = (rand() - 0.5) * torch.where(rand() < 0.76, 1.1, 3.5)
        point = unit(bearing) * (0.38 + 3.8 * rand())[:, None]
        base = track(point)
        previous = base + (rand(3) - 0.5) * 0.045
        detour = motions(base)
        prev_idx = (rand() * detour.shape[1]).long()
        prev_moving = detour[torch.arange(self.batch, device=self.device), prev_idx]
        previous = torch.where(rand(1) < 0.32, prev_moving, previous)
        previous = torch.where(rand(1) < 0.18, 0.0, previous)
        normals = unit((rand(1) - 0.5) * 1.57 + self.axes)
        walls = 0.33 + rand(4) * 3.0
        kind = rand()
        walls[:, 0] = torch.where(kind < 0.2, 0.108 + rand() * 0.95, walls[:, 0])
        radii = 0.21 + 0.39 * rand(posts)
        angles = (rand(posts) - 0.5) * 2 * math.pi
        angles[:, 0] = bearing + (rand() - 0.5) * 1.65
        gaps = 0.18 + 2.6 * rand(posts)
        gaps[:, 0] = torch.where(
            (kind >= 0.2) & (kind < 0.85), 0.104 + 1.15 * rand().square(), gaps[:, 0]
        )
        centers = unit(angles) * (radii + gaps)[..., None]
        scene = normals, walls, centers, radii
        ranges = self.observe(scene, self.surfaces(posts))
        return (ranges, point, base, previous), scene


def teacher_cost(scene, point, base, previous, margin):
    """Score moving detours with the preceding body command and short curved forecasts."""
    options = motions(base)
    u = options[..., :2]
    yaw = options[..., 2]
    v = rotate(previous[:, :2], -previous[:, 2])[:, None, :]
    # First-step lag, then the delayed peak of the current command.
    first = 0.29 * u + 0.74 * v
    second = 1.24 * u + 0.29 * rotate(u, yaw) + 0.71 * v
    far = second + rotate(u, yaw) + rotate(u, 1.65 * yaw)
    # Exact swept distance along every segment, including the turn.
    normals, walls, centers, radii = scene
    dist1 = clearance(scene, first)

    def after(start, end):
        delta = end - start
        wall = (walls[:, None] - end @ normals.transpose(1, 2)).amin(-1)
        rel = centers[:, None] - start[:, :, None]
        t = (rel * delta[:, :, None]).sum(-1) / delta.square().sum(-1, keepdim=True).clamp_min(1e-8)
        near = rel - t.clamp(0, 1)[..., None] * delta[:, :, None]
        return torch.minimum(wall, (near.norm(dim=-1) - radii[:, None]).amin(-1))

    dist2 = after(first, second)
    dist4 = after(second, far)
    progress = point.norm(dim=-1, keepdim=True) - (point[:, None] - far).norm(dim=-1)
    smooth = (options - previous[:, None]).square().sum(-1)
    tracking = (options - base[:, None]).square().sum(-1)
    # Avoid both near collisions and unnecessary takeover. Reward a consistent
    # sidestep when multiple equivalent detours exist in front of an obstacle.
    penalty = (
        12.0 * (dist1 < RADIUS)
        + 8.0 * (dist2 < RADIUS)
        + 3.0 * (dist4 < RADIUS)
        + 5.0 * ((RADIUS + margin - dist2) / 0.1).clamp(0, 2).square()
        + 2.0 * ((RADIUS + margin + 0.045 - dist4) / 0.14).clamp(0, 2).square()
        + 1.35 * smooth
        + 2.7 * tracking
        - 3.2 * progress
    )
    penalty[:, 0] -= 0.14
    return penalty


@torch.inference_mode()
def rollout(policy, batch, device, seed, steps=38):
    """Repeated reobservation with partial posts, damping and a fixed world waypoint."""
    sim = Simulator(batch, device, seed)
    rand = sim.rand
    length = 1.6 + 1.7 * rand()
    target = torch.stack((length, torch.zeros_like(length)), dim=-1)
    normals = unit(sim.axes[None].expand(batch, -1))
    walls = 0.95 + rand(4)
    walls[:, 0] += length
    # A straight free corridor, a grazing obstruction or a central obstacle.
    # Extra side obstacles stress occlusion, corners and the opposite side view.
    group = (rand() * 3).long()
    radii = 0.215 + 0.18 * rand(4)
    cx = 0.53 + (length[:, None] - 1.08) * rand(4)
    cy = (0.55 + 0.85 * rand(4)) * torch.where(rand(4) < 0.5, -1, 1)
    side = torch.where(rand() < 0.5, -1, 1)
    grazing = (radii[:, 0] + 0.05 + 0.22 * rand()) * side
    cy[:, 0] = torch.where(
        group == 0, cy[:, 0], torch.where(group == 1, grazing, (rand() - 0.5) * 0.35)
    )
    centers = torch.stack((cx, cy), dim=-1)
    surfaces = sim.surfaces(4)
    # Blend measured impulse responses and normalize the truncated DC gain.
    lo, hi = torch.tensor(IMPULSES, device=device)
    response = lo + rand(1) * (hi - lo)
    response = response / response.sum(1, keepdim=True)
    history = torch.zeros(batch, len(lo), 2, device=device)
    previous = torch.zeros(batch, 3, device=device)
    position = torch.zeros(batch, 2, device=device)
    yaw = (rand() - 0.5) * 1.3
    hit = torch.zeros(batch, dtype=torch.bool, device=device)
    success = hit.clone()
    path = torch.zeros_like(length)
    travel = path.clone()
    count = path.clone()
    changed = path.clone()
    for _ in range(steps):
        active = ~(hit | success)
        point = rotate(target - position, -yaw)
        local = (
            rotate(normals, -yaw[:, None]),
            walls - (normals * position[:, None]).sum(-1),
            rotate(centers - position[:, None], -yaw[:, None]),
            radii,
        )
        ranges = sim.observe(local, surfaces)
        base = track(point)
        action = policy(ranges, point, base, previous) if policy is not None else base
        count += active.float()
        changed += active & ((action - base).abs().amax(-1) > 1e-5)
        world = rotate(action[:, :2], yaw)
        history = torch.cat((world[:, None], history[:, :-1]), dim=1)
        displacement = (response[..., None] * history).sum(1)
        clearance_m = clearance(local, rotate(displacement, -yaw)[:, None])[:, 0]
        hit |= active & (clearance_m < RADIUS)
        moved = active & ~hit
        position += moved[:, None] * displacement
        path += moved * displacement.norm(dim=-1)
        travel += active * (action[:, :2].norm(dim=-1) < 0.02)
        success |= moved & ((position - target).norm(dim=-1) < 0.45)
        yaw += action[:, 2]
        previous = action
    progress = (length - (position - target).norm(dim=-1)) / length
    efficiency = success * ((length - 0.45) / path.clamp_min(0.01)).clamp_max(1)
    # Freeze this scalar before model selection. A collision is costlier than a timeout.
    score = (
        success.float()
        + 0.3 * efficiency
        + 0.25 * progress
        - 0.40 * hit.float()
        - 0.12 * changed / count
    )
    return {
        "seed": seed,
        "samples": batch,
        "steps": steps,
        "success": int(success.sum()),
        "collisions": int(hit.sum()),
        "timeouts": int((~(hit | success)).sum()),
        "arrival_by_group": [
            [int((success & (group == i)).sum()), int((group == i).sum())] for i in range(3)
        ],
        "mean_progress": float(progress.mean()),
        "efficiency": float(efficiency.mean()),
        "intervention_rate": float(changed.sum() / count.sum()),
        "stationary_command_rate": float(travel.sum() / count.sum()),
        "score": float(score.mean()),
    }


def train(args):
    if min(args.batch, args.steps, args.validation_size, args.interval) < 1:
        raise ValueError("Use positive training and validation sizes")
    device = args.device
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    selected = -math.inf
    path = args.output / "best.pt"
    start = time.monotonic()
    for candidate, (seed, margin) in enumerate(((415, 0.04), (701, 0.10), (887, 0.16))):
        torch.manual_seed(seed)
        net = FoundationNet().to(device)
        sim = Simulator(args.batch, device, seed)
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.0002)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, args.steps, eta_min=0.00005
        )
        for step in range(1, args.steps + 1):
            net.train()
            inputs, scene = sim.sample()
            costs = teacher_cost(scene, *inputs[1:], margin)
            regret = (costs - costs.amin(1, keepdim=True)).clamp_max(5)
            logits = net(*inputs)
            loss = (
                F.cross_entropy(logits, costs.argmin(1))
                + 0.30 * (logits.softmax(1) * regret).sum(1).mean()
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            if step % args.interval and step != args.steps:
                continue
            net.eval()
            stats = rollout(net.command, args.validation_size, device, 239001)
            config = {
                "candidate": candidate,
                "seed": seed,
                "margin_m": margin,
                "step": step,
                "batch": args.batch,
                "total_steps": args.steps,
                "parameters": sum(p.numel() for p in net.parameters()),
            }
            record = {"config": config, "training_loss": loss.item(), "validation": stats}
            print(
                round(time.monotonic() - start, 2), json.dumps(record, allow_nan=False), flush=True
            )
            records.append(record)
            if stats["score"] > selected:
                selected = stats["score"]
                temp = path.with_suffix(".partial")
                torch.save({"format": FORMAT, "model": net.state_dict(), "config": config}, temp)
                temp.replace(path)
    model = torch.load(path, map_location=device, weights_only=True)
    net.load_state_dict(model["model"])
    policies = {"base": None, "foundation": net.command}
    if args.previous:
        from scale_nav.tof_policy import LocalPlanner

        old = LocalPlanner(args.previous, mode="net")
        old.net.to(device)
        policies["previous_net"] = lambda *x: old.net.command(*x, mode="net")
    holdout = {
        name: rollout(policy, 2 * args.validation_size, device, 347090)
        for name, policy in policies.items()
    }
    result = {
        "device": device,
        "torch": str(torch.__version__),
        "candidates": records,
        "selected": model["config"],
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "previous_sha256": hashlib.sha256(args.previous.read_bytes()).hexdigest()
        if args.previous
        else None,
        "holdout": holdout,
        "seconds": time.monotonic() - start,
    }
    (args.output / "validation.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps({k: v for k, v in result.items() if k != "candidates"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--interval", type=int, default=2000)
    parser.add_argument("--validation-size", type=int, default=4096)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    train(parser.parse_args())
