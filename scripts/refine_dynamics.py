"""Refit only the JEPA forward path with matched one-step or recursive training."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from scale_nav.full_dataset import digest, epoch_batches, load_dict
from scale_nav.metric_transition import load_policy
from scripts.probe_metric_rollout import probe
from scripts.train_metric import prepare
from scripts.train_student import schedule, write_json

BATCH, EPOCHS, LR = 512, 5, 0.00008
PARTS = ("predictor", "action_encoder", "pred_proj")


def unlocked(model):
    """Freeze the representation, language alignment, inverse heads and readout."""
    model.eval().requires_grad_(False)
    for name in PARTS:
        getattr(model, name).requires_grad_(True)
    return [p for p in model.parameters() if p.requires_grad]


def unroll(model, states, actions, recursive):
    if states.size(1) != 4 or actions.size(1) != 3:
        raise ValueError("Expected four states and three transitions")
    predictions = []
    state = states[:, :1]
    for j in range(3):
        if not recursive:
            state = states[:, j : j + 1]
        action = model.action_encoder(actions[:, j : j + 1])
        state = model.forecast(state, action)
        predictions.append(state)
    return torch.cat(predictions, 1)


def load_data(nav):
    return prepare(
        SimpleNamespace(
            root=nav / "data/full",
            source=nav / "refs/ScaleNav",
            dual=True,
            siglip_text=None,
            text=nav / "runs/vla/text",
            reflected=nav / "runs/dec20/reflected.pt",
            pretrained=nav / "runs/full",
        )
    )


def run(nav, seed, mode):
    root = nav / "runs/dec20"
    parent = root / "upper/centered" / f"wp-{seed}"
    dest = root / "refit" / mode / f"wp-{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    pick = json.loads((parent / "selected.json").read_text())
    ck = load_dict(parent / "best.pt")
    if ck["seed"] != seed or digest(parent / "best.pt") != pick["sha256"]:
        raise ValueError("Wrong source model")
    d = load_data(nav)
    if ck["features"] != d.sha or ck["mirror"] != d.mirror_sha:
        raise ValueError("Different views")
    torch.testing.assert_close(d.mean.cpu(), ck["mean"])
    torch.testing.assert_close(d.std.cpu(), ck["std"])
    model = load_policy(ck, keep_predictor=True).cuda()
    params = unlocked(model)
    config = {
        "batch": BATCH,
        "epochs": EPOCHS,
        "lr": LR,
        "parent": pick["sha256"],
        "mode": mode,
        "seed": seed,
        "parameters": sum(p.numel() for p in params),
        "windows": len(d.windows),
    }
    print(config, flush=True)
    with torch.no_grad():
        z = torch.cat([model.encode(x) for x in d.x.split(512)])
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01, fused=True)
    random = torch.Generator(device=d.device).manual_seed(9130 + seed)
    total = EPOCHS * ((len(d.windows) + BATCH - 1) // BATCH)
    history = []
    step = 0
    for epoch in range(EPOCHS):
        losses = []
        for order in epoch_batches(len(d.windows), BATCH, random, d.device):
            step += 1
            opt.param_groups[0]["lr"] = schedule(step, total, LR)
            idx = d.windows[order]
            flip = torch.randint(2, (len(idx),), device=d.device, generator=random)
            sign = 1.0 - 2.0 * flip
            axes = torch.stack([torch.ones_like(sign), sign, sign], -1)[:, None]
            a = (d.physical[idx[:, :-1]] * axes - d.mean) / d.std
            states = z[idx + flip[:, None] * len(d.ids)]
            opt.zero_grad(set_to_none=True)
            pred = unroll(model, states, a, mode == "recursive")
            loss = F.mse_loss(pred, states[:, 1:])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
        history.append(float(torch.stack(losses).mean()))
        print(epoch + 1, step, history[-1], flush=True)
    if step != total:
        raise ValueError("Incomplete schedule")
    for key, tensor in model.state_dict().items():
        if key.split(".")[0] not in PARTS:
            torch.testing.assert_close(tensor.cpu(), ck["model"][key], atol=0, rtol=0)
    # Always use the final update, regardless of validation scores.
    torch.save({**ck, "refit": config, "model": model.state_dict()}, dest / "best.part")
    (dest / "best.part").replace(dest / "best.pt")
    test = load_policy(load_dict(dest / "best.pt"), keep_predictor=True).cuda()
    results = {str(h): probe(test, d, d.phrases[0, :, 1], h) for h in (1, 3)}
    record = {
        "seed": seed,
        "epoch": ck["epoch"],
        "sha256": digest(dest / "best.pt"),
        "config": config,
        "losses": history,
        "steps": step,
        "val": results,
    }
    write_json(dest / "selected.json", record)
    print("Validation", results, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("one", "recursive"))
    p.add_argument("--nav", type=Path, default=Path("/nav"))
    p.add_argument("--seed", type=int, required=True, choices=range(3))
    args = p.parse_args()
    run(args.nav, args.seed, args.mode)
