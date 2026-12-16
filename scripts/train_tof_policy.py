"""Distill short planar motion choices in randomly generated indoor ToF scenes."""

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from scale_nav.tof_policy import FORMAT, RADIUS, ToFPolicy, primitives


def unit(angle):
    return torch.stack((angle.cos(), angle.sin()), dim=-1)


def generate(net, batch, generator, posts=4):
    device = net.rays.device

    def rand(*dims):
        return torch.rand(batch, *dims, device=device, generator=generator)

    bearing = (rand() - 0.5) * torch.where(rand() < 0.78, 1.5, 2 * math.pi)
    waypoint = unit(bearing) * (0.12 + 3.5 * rand())[:, None]
    speed = 0.07 + 0.07 * rand()
    base = torch.stack(
        (
            speed * bearing.cos().clamp_min(0).square(),
            (0.065 * bearing.sin()).clamp(-0.05, 0.05),
            (0.58 * bearing).clamp(-0.23, 0.23),
        ),
        dim=1,
    )
    previous = (base + (rand(3) - 0.5) * net.limits).clamp(-net.limits, net.limits)
    previous = torch.where(rand(1) < 0.17, 0.0, previous)

    # Randomly oriented rectangular walls plus round posts/furniture. The vehicle
    # always starts outside the inflated obstacles, with extra near-field examples.
    normals = unit((rand(1) - 0.5) * 1.45 + torch.arange(4, device=device) * math.pi / 2)
    walls = 0.25 + rand(4) * 2.8
    walls[:, 0] = torch.where(rand() < 0.40, 0.135 + 0.68 * rand(), walls[:, 0])
    radii = 0.045 + 0.38 * rand(posts)
    angle = (rand(posts) - 0.5) * 2 * math.pi
    angle[:, 0] = (rand() - 0.5) * 1.35
    gaps = 0.14 + 2.3 * rand(posts).square()
    gaps[:, 0] = torch.where(rand() < 0.58, 0.13 + 0.56 * rand().square(), gaps[:, 0])
    centers = unit(angle) * (radii + gaps)[..., None]
    scene = (normals, walls, centers, radii)
    # Analytic intersections with vertical surfaces. Full ray length, including
    # elevation, plus a floor, 25 mm quantization and occasional missed returns.
    rays = net.rays
    flat = F.normalize(rays[:, 4, :, :2], dim=-1).reshape(32, 2)
    projection = flat @ normals.transpose(1, 2)
    wall_range = (walls[:, None] / projection.clamp_min(0.001)).amin(-1)
    along = flat @ centers.transpose(1, 2)
    discr = along.square() + radii[:, None].square() - centers.square().sum(-1)[:, None]
    hits = torch.where((discr > 0) & (along > 0), along - discr.clamp_min(0).sqrt(), 5.0)
    horizontal = torch.minimum(wall_range, hits.amin(-1)).view(batch, 4, 1, 8)
    depth = horizontal / rays[..., :2].norm(dim=-1)
    floor = (0.30 + 1.2 * rand(1, 1, 1)) / (-rays[..., 2]).clamp_min(0.001)
    depth = torch.minimum(depth, floor)
    depth = torch.where(rand(4, 8, 8) < 0.018, 4.0, depth + (rand(4, 8, 8) - 0.5) * 0.025)
    ranges = (depth * 40).round().clamp(1, 160) * 0.025
    return (ranges, waypoint, base, previous), scene


def clearance(scene, motion):
    """Exact minimum horizontal distance from a swept segment to any surface."""
    normals, walls, centers, radii = scene
    segment = motion[..., :2]
    wall = (walls[:, None] - (segment @ normals.transpose(1, 2)).clamp_min(0)).amin(-1)
    t = (segment @ centers.transpose(1, 2)) / segment.square().sum(-1, keepdim=True).clamp_min(1e-9)
    nearest = t.clamp(0, 1)[..., None] * segment[:, :, None, :]
    posts = ((centers[:, None] - nearest).norm(dim=-1) - radii[:, None]).amin(-1)
    return torch.minimum(wall, posts)


def objective(scene, motions, waypoint, base, previous):
    """One-step collision penalty plus a short constant-direction lookahead."""
    immediate = clearance(scene, motions)
    future = clearance(scene, motions * 3)
    progress = (
        waypoint.norm(dim=-1, keepdim=True)
        - (waypoint[:, None] - 3 * motions[..., :2]).norm(dim=-1)
    ) / 0.42
    change = (motions - base[:, None]).square().sum(-1)
    smooth = (motions - previous[:, None]).square().sum(-1)
    cost = (
        20.0 * (immediate < RADIUS)
        + 5.0 * ((0.175 - immediate) / 0.08).relu().square()
        + 2.8 * ((0.255 - future) / 0.2).relu().square()
        - 1.4 * progress
        + 2.2 * change
        + 0.55 * smooth
        + 0.03 * (motions[..., 0] == 0)
    )
    return cost, immediate, progress


@torch.inference_mode()
def evaluate(net, n, seed, posts):
    net.eval()
    generator = torch.Generator(device=net.rays.device).manual_seed(seed)
    inputs, scene = generate(net, n, generator, posts)
    ranges, waypoint, base, previous = inputs
    logits = net(*inputs)
    pure = net.network_motion(base, logits)
    raw = net.choose(ranges, base, logits)
    output = net.brake(ranges, raw)
    options = primitives(base)
    best = objective(scene, options, waypoint, base, previous)[0].argmin(-1)
    expert = options[torch.arange(n, device=base.device), best]
    motions = torch.stack((base, net.brake(ranges, base), raw, output, expert, pure), 1)
    cost, dist, progress = objective(scene, motions, waypoint, base, previous)
    threatened = dist[:, 0] < RADIUS
    result = {
        "samples": n,
        "seed": seed,
        "posts": posts,
        "radius_m": RADIUS,
        "label_accuracy": (logits.argmax(1) == best).float().mean().item(),
    }
    for j, name in enumerate(
        ("base", "brake_only", "neural_gated", "planner", "oracle", "net_only")
    ):
        hit = dist[:, j] < RADIUS
        result[name] = {
            "collisions": int(hit.sum()),
            "collision_fraction": hit.float().mean().item(),
            "new_collisions": int((hit & ~threatened).sum()),
            "mean_cost": cost[:, j].mean().item(),
            "mean_progress_3_steps_m": progress[:, j].mean().item() * 0.42,
            "mean_motion_m": motions[:, j, :2].norm(dim=1).mean().item(),
            "stationary_fraction": (motions[:, j, :2].norm(dim=1) < 0.001).float().mean().item(),
        }
    clear = net.command(torch.full_like(ranges, 4.0), waypoint, base, previous)
    result["empty_max_change"] = float((clear - base).abs().max())
    return result


def train(args):
    if min(args.steps, args.batch, args.interval) < 1:
        raise ValueError("Use positive steps, batch and interval")
    torch.manual_seed(args.seed)
    net = ToFPolicy().to(args.device)
    rng = torch.Generator(device=args.device).manual_seed(args.seed)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=0.00008)
    args.output.mkdir(parents=True, exist_ok=True)
    config = {
        "seed": args.seed,
        "steps": args.steps,
        "batch": args.batch,
        "interval": args.interval,
        "parameters": sum(p.numel() for p in net.parameters()),
        "device": args.device,
        "torch": str(torch.__version__),
        "samples": args.steps * args.batch,
    }
    target = args.output / "best.pt"
    best = math.inf
    start = time.monotonic()
    with (args.output / "training.jsonl").open("w") as log:
        for i in range(1, args.steps + 1):
            net.train()
            inputs, scene = generate(net, args.batch, rng)
            _, waypoint, base, previous = inputs
            motion = primitives(base)
            cost = objective(scene, motion, waypoint, base, previous)[0]
            regret = (cost - cost.amin(1, keepdim=True)).clamp_max(5.0)
            target_class = cost.argmin(1)
            logits = net(*inputs)
            weights = torch.where(target_class == 0, 0.40, 1.0)
            loss = (
                weights * F.cross_entropy(logits, target_class, reduction="none")
                + 0.3 * (logits.softmax(1) * regret).sum(1)
            ).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            if i % args.interval and i != args.steps and i != 1:
                continue
            val = evaluate(net, 8192, 83991, 4)
            row = {
                "step": i,
                "loss": loss.item(),
                "seconds": time.monotonic() - start,
                "validation": val,
            }
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            print(i, round(row["seconds"], 2), round(row["loss"], 3), val["planner"], flush=True)
            if val["planner"]["mean_cost"] < best:
                best = val["planner"]["mean_cost"]
                tmp = target.with_suffix(".partial")
                torch.save(
                    {"format": FORMAT, "model": net.state_dict(), "step": i, "config": config}, tmp
                )
                tmp.replace(target)
    checkpoint = torch.load(target, map_location=args.device, weights_only=True)
    net.load_state_dict(checkpoint["model"])
    test = evaluate(net, 32768, 194732, 6)
    report = {"config": config, "selected_step": checkpoint["step"], "synthetic_holdout": test}
    (args.output / "validation.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--interval", type=int, default=500)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seed", type=int, default=401)
    train(parser.parse_args())
