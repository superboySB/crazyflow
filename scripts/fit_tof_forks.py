"""Matched actor fitting and action-conditioned latent supervision from forked flights."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from scale_nav.tof_foundation import motions
from scale_nav.tof_transition import FORMAT, ToFTransitionNet
from scripts.tof_pairs import trajectory_cost
from scripts.train_tof_foundation import Simulator, rotate, track
from scripts.train_tof_transition import choose, load, losses, probe, real, synthetic


def sample_forks(data, indices, choice, margin):
    row = choose(data, indices)
    point, previous = row["point"], row["previous"]
    base = track(point)
    costs = trajectory_cost(point, base, previous, row["paths"], row["clearance"], margin)
    # Half expert and half randomized transitions. Candidate sweeps also train the BC teacher.
    pick = torch.where(choice < 11, choice, costs.argmin(1))
    i = torch.arange(len(pick), device=pick.device)
    inputs = (
        row["ranges"].float() * 0.02,
        row["future"][i, pick].float() * 0.02,
        point,
        base,
        previous,
        costs,
        motions(base)[i, pick],
        row["clearance"][i, pick, 0] > 0,
    )
    return inputs, row


def fork_loss(net, row):
    # Same pose, body state and target for every alternative. Centering across actions
    # cancels any common drift and isolates the action-dependent part of delta-z.
    point, previous = row["point"], row["previous"]
    issued = motions(track(point)).flatten(0, 1)
    prev = previous.repeat_interleave(11, 0)
    valid = (row["clearance"][:, :, 0] > 0).float().unsqueeze(-1)
    current = net.encode(row["ranges"].float() * 0.02).repeat_interleave(11, 0)
    predicted = net.predict(current, issued, prev)
    with torch.no_grad():
        true = net.encode(row["future"].flatten(0, 1).float() * 0.02)
        target = true - current
    error = (predicted - target).reshape(len(point), 11, -1)
    count = valid.sum(1, keepdim=True).clamp_min(1)
    centered = error - (error * valid).sum(1, keepdim=True) / count
    relative = ((centered.square() + 0.2 * error.square()).mean(-1, keepdim=True) * valid).sum()
    scale = valid.sum().clamp_min(1)
    # Match the frozen-gradient hazard readout of the measured next observation.
    displacement = 0.29 * issued[:, :2] + 0.74 * rotate(prev[:, :2], -prev[:, 2])
    goal = rotate(point.repeat_interleave(11, 0) - displacement, -issued[:, 2])
    context = net.context(goal, track(goal), issued)
    forecast = F.layer_norm(current + predicted, (96,))
    with torch.no_grad():
        ref = net.danger(torch.cat((true, context), 1)).sigmoid()
    estimate = net.danger(torch.cat((forecast, context), 1)).sigmoid()
    gap = (estimate - ref).square().mean(-1).reshape_as(valid)
    return relative / scale, (gap * valid).sum() / scale


def fit(args):
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    if ckpt["format"] != FORMAT or ckpt["step"] != cfg["steps"]:
        raise ValueError("Start both policies at the end of the same training budget")
    data, info = load(args.forks, "cuda")
    original, meta = load(args.pairs / "train", "cuda")
    dev, dmeta = load(args.pairs / "dev", "cuda")
    if (
        info["names"] != cfg["train"]["names"]
        or info["names"] != meta["names"]
        or dmeta["names"] != cfg["dev"]["names"]
        or set(dmeta["names"]) & set(info["names"])
    ):
        raise ValueError("Mixed training and development data")
    if data["future"].shape[1:] != (11, 4, 8, 8):
        raise ValueError("Expected all eleven action-conditioned observations")
    net = ToFTransitionNet().cuda()
    net.load_state_dict(ckpt["model"])
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.00024, weight_decay=0.0003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=0.000024)
    rng = torch.Generator(device="cuda").manual_seed(cfg["seed"] + 712)
    sim = Simulator(512, "cuda", cfg["seed"] + 713)
    # Oversample when the nominal forward trajectory passes near the boundary.
    tricky = (data["clearance"][:, 0].amin(1) < 0.12).nonzero().flatten()
    args.output.mkdir(parents=True, exist_ok=True)
    print("difficult states", len(tricky), "of", info["samples"], flush=True)
    log = []

    def sample(n, size=512):
        return torch.randint(n, (size,), device="cuda", generator=rng)

    for step in range(1, args.steps + 1):
        index = torch.cat((sample(info["samples"]), tricky[sample(len(tricky))]))
        first, fork = sample_forks(data, index, sample(22, 1024), args.margin)
        other = real(choose(original, sample(meta["samples"])), args.margin)
        fake = synthetic(sim, args.margin)
        batch = [torch.cat(values) for values in zip(first, other, fake, strict=True)]
        optimizer.zero_grad(set_to_none=True)
        metrics = losses(net, batch, not cfg["supervised"])
        if not cfg["supervised"]:
            relative, gap = fork_loss(net, fork)
            metrics.update(relative=relative, gap=gap)
            metrics["loss"] = metrics["loss"] + 0.8 * relative + 0.6 * gap
        metrics["loss"].backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step in (1, 100) or step % 600 == 0 or step == args.steps:
            row = {"step": step, **{k: float(v.detach()) for k, v in metrics.items()}}
            log.append(row)
            print(row, flush=True)
    record = {
        "format": FORMAT,
        "config": cfg,
        "model": net.state_dict(),
        "step": ckpt["step"],
        "fork_training": {
            "steps": args.steps,
            "margin": args.margin,
            "data": info,
            "difficult": len(tricky),
            "initial_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        },
    }
    torch.save(record, args.output / "terminal.pt")
    summary = {
        "history": log,
        "probe": probe(net.eval(), dev, args.margin),
        "sha256": hashlib.sha256((args.output / "terminal.pt").read_bytes()).hexdigest(),
    }
    (args.output / "results.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print("done", summary["sha256"], summary["probe"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "pairs", "forks", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--margin", type=float, default=0.10)
    fit(parser.parse_args())
