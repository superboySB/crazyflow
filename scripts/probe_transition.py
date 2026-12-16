"""Probe single-step dynamics on unique demonstration validation pairs, with no context."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from scale_nav.full_dataset import FullData, digest, load_dict
from scale_nav.transition import make_transition
from scripts.train_student import write_json
from scripts.train_transition import bind


def valid_pairs(data):
    idx = data.eval_idx[~data.stop[data.eval_idx]]
    if not torch.equal(data.ids[idx], data.ids[idx + 1]):
        raise ValueError("Invalid terminal mask")
    return idx


@torch.inference_mode()
def probe(model, data):
    idx = valid_pairs(data)
    x = data.images["siglip"]

    def encode(ix):
        return torch.cat([model.encode(x[j]) for j in ix.split(512)])

    current, following = encode(idx), encode(idx + 1)
    actions = data.actions[idx]

    def predict(act):
        return torch.cat(
            [
                model.forecast(state[:, None], model.action_encoder(u[:, None]))[:, 0]
                for state, u in zip(current.split(512), act.split(512), strict=True)
            ]
        )

    forecast = predict(actions)
    shuffled = predict(actions.roll(len(idx) // 2, 0))
    missing = predict(torch.zeros_like(actions))  # Training mean, not a physical hover.
    ids = data.ids[idx]

    def decode(prev):
        parts = [
            model.decode(
                current[j, None], data.phrases[ids[j], 1], data.hints[ids[j], 1], prev[j, None]
            )[:3]
            for j in torch.arange(len(idx), device=idx.device).split(512)
        ]
        return [torch.cat(v)[:, 0] for v in zip(*parts, strict=True)]

    pred, _, intent = decode(data.prev[idx])
    reset, _, _ = decode(torch.zeros_like(actions) - data.mean / data.std)

    def error(point):
        return (point - data.goal[idx]).norm(dim=-1).mean().item()

    return {
        "pairs": len(idx),
        "next_mse": F.mse_loss(forecast, following).item(),
        "shuffled_mse": F.mse_loss(shuffled, following).item(),
        "mean_action_mse": F.mse_loss(missing, following).item(),
        "copy_mse": F.mse_loss(current, following).item(),
        "forward_delta_cos": F.cosine_similarity(forecast - current, following - current, dim=-1)
        .mean()
        .item(),
        "text_delta_cos": F.cosine_similarity(intent, following - current, dim=-1).mean().item(),
        "nonterminal_waypoint_m": error(pred),
        "reset_previous_waypoint_m": error(reset),
    }


def main(args):
    data = FullData(args.root, args.source, "simulation", ["sig-umt"], device=args.device)
    result = []
    for seed in range(3):
        directory = args.checkpoints / f"wp-{seed}"
        path = directory / "best.pt"
        choice = json.loads((directory / "selected.json").read_text())
        if digest(path) != choice["sha256"] or choice["seed"] != seed:
            raise ValueError("Unverified checkpoint")
        ckpt = load_dict(path)
        if (
            ckpt["kind"] not in ("transition_jepa", "transition_residual")
            or ckpt["epoch"] != choice["epoch"]
        ):
            raise ValueError("Expected selected transition checkpoint")
        model = make_transition(seed, residual=ckpt["kind"] == "transition_residual")
        model.load_state_dict(ckpt["model"])
        data.bind_text("umt5", ckpt["text_fit"])
        for k, value in ckpt["text_fit"].items():
            torch.testing.assert_close(value, data.fits["umt5"][k].cpu(), atol=0, rtol=0)
        bind(data, args.text)
        row = probe(model.eval().to(args.device), data)
        result.append(dict(seed=seed, sha256=choice["sha256"], **row))
        print(seed, row, flush=True)
    write_json(args.output, {"seeds": result})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "source", "checkpoints", "text", "output"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--device", default="cpu")
    main(p.parse_args())
