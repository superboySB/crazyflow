"""Matched action-conditioned and classification controls for a four-view waypoint planner."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from cka_losses import tangent_hybrid_loss
from torch.nn import functional as F

from scale_nav.tof_foundation import motions
from scale_nav.tof_transition import FORMAT, ToFTransitionNet
from scripts.tof_pairs import forecast, trajectory_cost
from scripts.train_tof_foundation import Simulator, rollout, rotate, teacher_cost, track


def real(data, margin):
    ranges = data["ranges"].float() * 0.02
    future = data["future"].float() * 0.02
    point = data["point"]
    previous = data["previous"]
    base = track(point)
    paths = forecast(base, previous)
    costs = trajectory_cost(point, base, previous, paths, data["clearance"], margin)
    return ranges, future, point, base, previous, costs, data["issued"], data["valid"]


def synthetic(sim, margin):
    (_, point, base, previous), scene = sim.sample()
    surfaces = sim.surfaces(4)
    ranges = sim.observe(scene, surfaces)
    costs = teacher_cost(scene, point, base, previous, margin)
    options = motions(base)
    idx = torch.where(sim.rand() < 0.55, costs.argmin(1), (sim.rand() * options.size(1)).long())
    issued = options[torch.arange(sim.batch, device=sim.device), idx]
    delta = 0.29 * issued[:, :2] + 0.74 * rotate(previous[:, :2], -previous[:, 2])
    yaw = issued[:, 2:3]
    n, w, c, r = scene
    new = (rotate(n, -yaw), w - (n * delta[:, None]).sum(-1), rotate(c - delta[:, None], -yaw), r)
    future = sim.observe(new, surfaces)
    valid = (new[1].amin(1) > 0.12) & ((new[2].norm(dim=-1) - r).amin(1) > 0.12)
    return ranges, future, point, base, previous, costs, issued, valid


def load(root, device):
    info = json.loads((root / "metadata.json").read_text())
    arrays = []
    for i in range(info["count"]):
        arrays.append(torch.load(root / f"part-{i:03d}.pt", map_location=device, weights_only=True))
    result = {k: torch.cat([v[k] for v in arrays]) for k in arrays[0]}
    if len(result["ranges"]) != info["samples"] or int(result["scene"].max()) >= len(info["names"]):
        raise ValueError("Incorrect training room cache")
    return result, info


def choose(data, idx):
    return {k: v[idx] for k, v in data.items()}


def losses(model, inputs, transition):
    obs, future, point, base, previous, costs, issued, valid = inputs
    z = model.encode(obs)
    c = model.context(point, base, previous)
    scores, danger, m = model.policy(z, c)
    labels = costs.argmin(1)
    regret = (costs - costs.amin(1, keepdim=True)).clamp_max(5)
    rank = F.cross_entropy(scores, labels) + 0.38 * (scores.softmax(1) * regret).sum(1).mean()
    hazard = F.binary_cross_entropy_with_logits(danger, (costs > 2.0).float())
    main = rank + 0.20 * hazard
    if not transition:
        return {"loss": main, "rank": rank, "danger": hazard}
    z_next = model.encode(future)
    dz = z_next - z
    forward = model.predict(z, issued, previous)
    pred = F.mse_loss(forward[valid], dz[valid].detach())
    # Restrict intent supervision to physical transitions with the best candidate.
    chosen = (motions(base) - issued[:, None]).square().sum(-1).argmin(-1)
    correct = (chosen == labels) & valid
    tangent = tangent_hybrid_loss(
        m[correct], dz[correct].detach(), w_cos=1, w_l1=2, w_norm=1, w_cka=0.6, w_pair=0.5
    )["loss"]
    inverse = F.cross_entropy(model.inverse(z, dz, c)[valid], chosen[valid])
    total = main + 0.35 * pred + 0.10 * tangent + 0.20 * inverse
    return {
        "loss": total,
        "rank": rank,
        "danger": hazard,
        "forward": pred,
        "inverse": inverse,
        "tangent": tangent,
    }


@torch.inference_mode()
def probe(model, data, margin):
    metrics = []
    for idx in torch.arange(len(data["ranges"]), device=data["ranges"].device).split(4096):
        obs, future, point, base, previous, costs, issued, valid = real(choose(data, idx), margin)
        z = model.encode(obs)
        dz = model.encode(future) - z
        forecast = model.predict(z, issued, previous)
        shuffled = model.predict(z, issued.roll(len(z) // 2, 0), previous)
        scores, _, intent = model.policy(z, model.context(point, base, previous))
        decision = scores.argmax(-1)
        regret = (costs.gather(1, decision[:, None]).squeeze(1) - costs.amin(1)).clamp_max(5)
        metrics.append(
            torch.stack(
                [
                    regret.mean(),
                    (decision == costs.argmin(1)).float().mean(),
                    F.mse_loss(forecast[valid], dz[valid]),
                    F.mse_loss(shuffled[valid], dz[valid]),
                    dz[valid].square().mean(),
                    F.cosine_similarity(intent[valid], dz[valid]).mean(),
                ]
            )
        )
    return dict(
        zip(
            ["regret", "accuracy", "mse", "shuffled", "copy", "intent_cos"],
            torch.stack(metrics).mean(0).tolist(),
            strict=True,
        )
    )


def train(args):
    dev = args.device
    train, train_info = load(args.pairs / "train", dev)
    development, dev_info = load(args.pairs / "dev", dev)
    if set(train_info["names"]) & set(dev_info["names"]):
        raise ValueError("Scene leakage")
    if args.rooms:
        from scripts.probe_tof_rooms import rollout_room
        from scripts.tof_raycast import Rooms

        heldout = Rooms(args.rooms, dev_info["names"], dev)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = torch.Generator(device=dev).manual_seed(347 + args.seed)
    sim = Simulator(args.batch, dev, 7912 + args.seed)
    net = ToFTransitionNet().to(dev)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.0003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=0.00006)
    config = {
        k: getattr(args, k) for k in ["seed", "steps", "batch", "margin", "supervised", "interval"]
    }
    config.update(
        train=train_info, dev=dev_info, parameters=sum(p.numel() for p in net.parameters())
    )
    if args.rooms:
        config["selection"] = "0.6 room + 0.4 synthetic - 0.05 regret"
    start = time.monotonic()
    best = float("-inf")
    records = []
    print("training", config, flush=True)
    for step in range(1, args.steps + 1):
        net.train()
        idx = torch.randint(len(train["ranges"]), (args.batch,), generator=rng, device=dev)
        batch = real(choose(train, idx), args.margin)
        synth = synthetic(sim, args.margin)
        inputs = [torch.cat([a, b]) for a, b in zip(batch, synth, strict=True)]
        optimizer.zero_grad(set_to_none=True)
        row = losses(net, inputs, not args.supervised)
        row["loss"].backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if step in (1, 100):
            print(
                step,
                round(time.monotonic() - start, 2),
                {k: v.item() for k, v in row.items()},
                flush=True,
            )
        if step % args.interval and step != args.steps:
            continue
        net.eval()
        stats = probe(net, development, args.margin)
        closed = rollout(net.command, 8192, dev, 239001)
        score = closed["score"] - 0.12 * stats["regret"]
        validation = {}
        if args.rooms:
            validation = rollout_room(heldout, net)
            score = 0.6 * validation["score"] + 0.4 * closed["score"] - 0.05 * stats["regret"]
        rec = {
            "rooms": validation,
            "step": step,
            "score": score,
            "probe": stats,
            "synthetic": closed,
            "seconds": time.monotonic() - start,
        }
        records.append(rec)
        print(json.dumps(rec, allow_nan=False), flush=True)
        if score > best:
            best = score
            path = out / "best.pt"
            torch.save(
                {"format": FORMAT, "model": net.state_dict(), "config": config, "step": step},
                path.with_suffix(".partial"),
            )
            path.with_suffix(".partial").replace(path)
    ckpt = torch.load(out / "best.pt", weights_only=True, map_location=dev)
    net.load_state_dict(ckpt["model"])
    result = {
        "config": config,
        "selected_step": ckpt["step"],
        "history": records,
        "sha256": hashlib.sha256((out / "best.pt").read_bytes()).hexdigest(),
        "holdout": rollout(net.command, 16384, dev, 347090),
    }
    (out / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("done", result["sha256"], result["holdout"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--rooms", type=Path, help="Include perturbed development-room rollouts for selection"
    )
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--interval", type=int, default=1500)
    p.add_argument("--margin", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=701)
    p.add_argument("--device", default="cuda")
    p.add_argument("--supervised", action="store_true")
    train(p.parse_args())
