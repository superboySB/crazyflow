"""Adapt matched ToF controllers with 500 Hz training rollouts and fresh sensor transitions."""

import argparse
import json
from pathlib import Path

import torch

from scale_nav.tof_guard import GuardNet
from scale_nav.tof_transition import FORMAT, ToFTransitionNet
from scripts.probe_tof_rooms import rollout_room
from scripts.sweep_tof_recovery import generate
from scripts.train_tof_foundation import Simulator
from scripts.train_tof_transition import choose, load, losses, real, synthetic


def train(args):
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    cfg = state["config"]
    src, info = load(args.pairs_root / "train", "cuda")
    data, actual = load(args.actual, "cuda")
    if cfg["train"]["names"] != actual["names"] or actual["names"] != info["names"]:
        raise ValueError("Training scene mismatch")
    rooms = generate(args, "dev", 20320414)
    if rooms.names != cfg["dev"]["names"] or set(rooms.names) & set(actual["names"]):
        raise ValueError("Unexpected development set")
    model = ToFTransitionNet().cuda()
    model.load_state_dict(state["model"])
    check = GuardNet().cuda().eval()
    check.settings = torch.tensor([[0.5, 48.0, 5.0, 1.5, 0.25, 1.0, 0.5]], device="cuda")
    sim = Simulator(512, "cuda", 137)
    rng = torch.Generator(device="cuda").manual_seed(5154)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00025, weight_decay=0.0003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=0.000025)
    tricky = (data["swept"] < 0.17).nonzero().flatten()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    history = []
    best = -float("inf")
    print("flight training", len(tricky), actual, flush=True)

    def sample(n):
        return torch.randint(n, (512,), device="cuda", generator=rng)

    for step in range(1, args.steps + 1):
        index = torch.cat((sample(actual["samples"]), tricky[sample(len(tricky))]))
        first = real(choose(data, index), args.margin)
        other = real(choose(src, sample(info["samples"])), args.margin)
        fake = synthetic(sim, args.margin)
        batch = [torch.cat(values) for values in zip(first, other, fake, strict=True)]
        optimizer.zero_grad(set_to_none=True)
        row = losses(model, batch, not cfg["supervised"])
        row["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if step % 600 != 0 and step != args.steps:
            continue
        check.load_state_dict(model.state_dict())
        result = rollout_room(rooms, check, 1, 6767)
        rates = result["all"]
        score = (rates["reached"] - 0.6 * rates["collision"]) / rates["n"] + 0.12 * result[
            "efficiency"
        ]
        print(step, score, rates, flush=True)
        history.append(
            {
                "step": step,
                "score": score,
                "dev": result,
                "loss": {k: float(v.detach()) for k, v in row.items()},
            }
        )
        if score > best:
            best = score
            record = {
                "format": FORMAT,
                "model": model.state_dict(),
                "config": cfg,
                "step": state["step"],
                "adaptation": {
                    "step": step,
                    "margin": args.margin,
                    "actual": actual,
                    "steps": args.steps,
                },
            }
            torch.save(record, out / "best.pt")
    (out / "adaptation.json").write_text(json.dumps(history, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("rooms", "meshes", "checkpoint", "actual", "pairs-root", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--pairs", type=int, default=128)
    p.add_argument("--steps", type=int, default=2400)
    p.add_argument("--margin", type=float, default=0.105)
    train(p.parse_args())
