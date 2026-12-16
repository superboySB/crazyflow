"""Train a map-free waypoint JEPA with demonstration endpoint supervision."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from scale_nav.data import habitat_yaw, load_episodes
from scale_nav.full_dataset import FullData, digest, epoch_batches, load_dict
from scale_nav.waypoint import NEAR, directional_hint, make_waypoint, targets
from scripts.train_student import schedule, write_json


def prepare(data):
    episodes = load_episodes(data.source)
    data.goal = torch.as_tensor(
        np.concatenate([targets(ep) for ep in episodes]), device=data.device
    )
    headings = [habitat_yaw(ep.quats) for ep in episodes]
    delta = np.concatenate([angle[0] - angle for angle in headings])
    data.yaw = torch.as_tensor(delta, dtype=torch.float32, device=data.device)[:, None]
    data.hints = torch.tensor([directional_hint(k) for k in data.keys], device=data.device)
    if len(data.goal) != len(data.ids) or data.goal[data.stop].abs().max() != 0:
        raise ValueError("Waypoint frame mismatch")


def batch(data, order):
    idx = data.windows[order]
    ep = data.ids[idx[:, 0]]
    first = data.starts[ep]
    final = first + data.lengths[ep] - 1
    all_idx = torch.cat((idx, first[:, None]), 1)
    cmd = data.commands[ep]
    x = data.images["siglip"]
    return (
        x[idx],
        x[first],
        x[final],
        data.texts["umt5"][cmd],
        data.hints[cmd],
        data.yaw[all_idx],
        data.actions[idx[:, :-1]],
        data.goal[all_idx],
    )


@torch.inference_mode()
def evaluate(model, data, diagnose=False):
    model.eval()
    idx = data.eval_idx
    ids = data.ids[idx]
    start = data.starts[ids]
    first = idx == start
    cmd = data.commands[ids]
    x = data.images["siglip"]

    def encode(ix):
        return torch.cat([model.encode(x[j]) for j in ix.split(512)])

    z = encode(idx)
    init = z[torch.searchsorted(idx, start)]

    def predict(c):
        return model.decode(z, init, data.texts["umt5"][c], data.hints[c], data.yaw[idx])[:2]

    pred, logits = predict(cmd)
    target = data.goal[idx]
    residual = (pred - target).norm(dim=-1)
    distance = target.norm(dim=-1)
    near = distance <= NEAR
    tp = ((logits >= 0) & near).sum()
    metrics = {
        "frames": len(idx),
        "episodes": int(first.sum()),
        "mean_error_m": residual.mean().item(),
        "start_error_m": residual[first].mean().item(),
        "near_error_m": residual[near].mean().item(),
        "stop_precision": (tp / (logits >= 0).sum().clamp_min(1)).item(),
        "stop_recall": (tp / near.sum()).item(),
    }
    metrics["selection"] = (
        0.5 * metrics["mean_error_m"]
        + 0.3 * metrics["start_error_m"]
        + 0.2 * metrics["near_error_m"]
    )
    if diagnose:
        unique, inverse = cmd.unique(sorted=True, return_inverse=True)
        swapped, _ = predict(unique.roll(1)[inverse])
        metrics["shuffled_start_error_m"] = (
            (swapped[first] - target[first]).norm(dim=-1).mean().item()
        )
        metrics["shuffled_start_change_m"] = (
            (swapped[first] - pred[first]).norm(dim=-1).mean().item()
        )
    return metrics


def run(args, data, seed, *, transition=False):
    if transition:
        from scripts import train_transition as task

        sample, validate = task.batch, task.evaluate
    else:
        sample, validate = batch, evaluate
    family = "transition" if transition else "endpoint"
    kind = family + ("_supervised" if args.supervised_only else "_jepa")
    residual = transition and args.residual
    if residual:
        kind = "transition_residual"
    dest = args.output / f"wp-{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    source = args.pretrained / f"sig-umt-{seed}" / "pretrain.pt"
    pre = load_dict(source)
    if pre["config"]["seed"] != seed or pre["config"]["name"] != "sig-umt":
        raise ValueError("Unexpected initialization")
    data.bind_text("umt5", pre["text_fit"])
    if any(not torch.equal(data.fits["umt5"][k].cpu(), v) for k, v in pre["text_fit"].items()):
        raise ValueError("Different text transformation")
    net = (
        task.make_transition(seed, residual=residual) if transition else make_waypoint(seed)
    ).cuda()
    if transition:
        task.bind(data, args.text)
        data.residual = residual
    for name, w in pre["modules"].items():
        if not (transition and name == "intent_head"):
            getattr(net, name).load_state_dict(w)
    steps = (len(data.windows) + args.batch - 1) // args.batch
    config = {
        "seed": seed,
        "variant": "sig-umt",
        "kind": kind,
        "train_episodes": len(data.tr),
        "validation_episodes": len(data.va),
        "train_scenes": len({r["group"] for r in data.tr}),
        "validation_scenes": len({r["group"] for r in data.va}),
        "windows": len(data.windows),
        "steps": steps * args.epochs,
        "epochs": args.epochs,
        "batch": args.batch,
        "lr": args.lr,
        "trainable": sum(p.numel() for p in net.parameters() if p.requires_grad),
        "feature_manifest_sha256": data.sha,
        "pretrain_sha256": digest(source),
        "labels_sha256": digest(data.root / "pack" / "labels.npz"),
        "text_sha256": digest(data.root / "text" / "simulation-umt5.pt"),
        "near_m": NEAR,
        "selection": "0.5 * all + 0.3 * start + 0.2 * near validation error (m)",
    }
    if transition:
        config.update(horizon=task.HORIZON, diverse_sha256=digest(args.text / "diverse-umt5.pt"))
    if (dest / "selected.json").exists():
        if (
            config != json.loads((dest / "config.json").read_text())
            or digest(dest / "best.pt")
            != json.loads((dest / "selected.json").read_text())["sha256"]
        ):
            raise ValueError("Existing run differs")
        return
    write_json(dest / "config.json", config)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.001, fused=True)
    gen = torch.Generator(device="cuda").manual_seed(2345 + seed)
    best = float("inf")
    start = time.monotonic()
    step = 0
    with (dest / "metrics.jsonl").open("w") as out:
        for epoch in range(1, args.epochs + 1):
            logs = []
            net.train()
            for order in epoch_batches(len(data.windows), args.batch, gen, data.device):
                step += 1
                opt.param_groups[0]["lr"] = schedule(step, config["steps"], args.lr)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    row = net(*sample(data, order))
                if args.supervised_only:
                    # Keep identical dropout draws and BN inputs. Auxiliary terms are logged only.
                    row["loss"] = 4 * row["waypoint"] + row.get("start", 0.0) + row["stop"]
                row["loss"].backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    net.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                logs.append(torch.stack([v.detach() for v in row.values()] + [norm]))
                if step in (1, 100):
                    print(seed, step, logs[-1].tolist(), time.monotonic() - start, flush=True)
            val = validate(net, data)
            stats = dict(zip([*row, "grad"], torch.stack(logs).mean(0).tolist(), strict=True))
            line = {
                "epoch": epoch,
                "seed": seed,
                "step": step,
                "train": stats,
                "val": val,
                "seconds": time.monotonic() - start,
            }
            out.write(json.dumps(line, allow_nan=False) + "\n")
            out.flush()
            print(json.dumps(line), flush=True)
            if val["selection"] < best:
                best = val["selection"]
                torch.save(
                    {
                        "kind": kind,
                        "epoch": epoch,
                        "seed": seed,
                        "model": net.state_dict(),
                        "text_fit": data.fits["umt5"],
                        "mean": data.mean,
                        "std": data.std,
                    },
                    dest / "best.partial",
                )
                (dest / "best.partial").replace(dest / "best.pt")
    ckpt = load_dict(dest / "best.pt")
    net.load_state_dict(ckpt["model"])
    val = validate(net, data, True)
    if abs(val["selection"] - best) > 1.0e-5 or step != config["steps"]:
        raise ValueError("Selection mismatch")
    write_json(
        dest / "selected.partial",
        {
            "seed": seed,
            "label": "wp",
            "epoch": ckpt["epoch"],
            "val": val,
            "sha256": digest(dest / "best.pt"),
        },
    )
    (dest / "selected.partial").replace(dest / "selected.json")
    print("Done", seed, flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "pretrained", "output"):
        p.add_argument("--" + k, required=True, type=Path)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument(
        "--supervised-only",
        action="store_true",
        help="Keep matched initialization and forward passes, optimize only waypoint and STOP supervision",
    )
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.0003)
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    data = FullData(args.root, args.source, "simulation", ["sig-umt"])
    prepare(data)
    for seed in args.seeds:
        run(args, data, seed)
