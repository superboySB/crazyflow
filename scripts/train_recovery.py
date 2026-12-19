"""Adapt the single-frame transition policy to off-path views without inventing flight actions."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from scale_nav.data import load_episodes
from scale_nav.full_dataset import digest, epoch_batches, load_dict
from scale_nav.metric_transition import MetricTransition
from scale_nav.transition import advance
from scale_nav.waypoint import NEAR
from scripts.render_recovery import COUNT, sampling
from scripts.train_metric import batch, evaluate, prepare
from scripts.train_student import schedule, write_json


def load_views(d, root):
    episodes = load_episodes(d.source)
    samples = [sampling(e, i) for i, e in enumerate(episodes)]
    draws, offsets = zip(*samples, strict=True)
    starts = d.starts
    d.frame = torch.tensor(np.stack(draws), device=d.device) + starts[:, None]
    d.offset = torch.tensor(np.stack(offsets), device=d.device, dtype=torch.float32)
    d.views = torch.empty(2, len(episodes), COUNT, 17, 1536, device=d.device, dtype=torch.float16)
    d.loc = torch.empty(len(episodes), COUNT, 3, device=d.device)
    folders = sorted({e.scene_id for e in episodes})

    def read(scene):
        path = root / (scene + ".pt")
        for _ in range(720):
            if path.exists():
                data = load_dict(path)
                return scene, data, digest(path)
            time.sleep(2)
        raise TimeoutError(scene)

    first = 0
    fp = hashlib.sha256()
    # Bounded blocks prevent the CPU process from holding an extra full cache.
    with ThreadPoolExecutor(8) as pool:
        for i in range(0, len(folders), 32):
            for scene, entry, sha in pool.map(read, folders[i : i + 32]):
                end = first + len(entry["ids"])
                if entry["ids"] != list(range(first, end)) or any(
                    e.scene_id != scene for e in episodes[first:end]
                ):
                    raise ValueError(scene)
                d.views[:, first:end].copy_(entry["features"])
                d.loc[first:end].copy_(entry["labels"])
                first = end
                fp.update(sha.encode())
            if i % 128 == 0:
                print("Recovery features", first, flush=True)
    expected = advance(d.goal[d.frame], d.offset)
    yaw = d.loc[..., 2] - (d.yaw[d.frame] + d.offset[..., 2])
    if (
        first != len(episodes)
        or not torch.isfinite(d.loc).all()
        or (expected - d.loc[..., :2]).abs().max() > 1e-4
        or (yaw.cos() - 1).abs().max() > 1e-4
    ):
        raise ValueError("Perturbed view pose labels disagree with physical coordinate transforms")
    return fp.hexdigest()


def paired_views(net, d):
    n = 192
    device = d.device
    ep = d.train_ids[torch.randint(len(d.train_ids), (n,), device=device)]
    f, c = torch.randint(2, (2, n), device=device)
    k = torch.randint(COUNT, (n,), device=device)
    idx = d.frame[ep, k]
    sign = 1.0 - 2.0 * f
    axes = torch.stack([torch.ones_like(sign), sign, sign], -1)
    text = d.phrases[f, ep, c]
    frame = d.x[idx + len(d.ids) * f]
    perturbed = d.views[f, ep, k]
    shift = d.offset[ep, k] * axes
    y = d.loc[ep, k] * axes
    hint = torch.zeros(n, 2, 3, device=device)
    hint[:, 0, 2] = d.yaw[idx] * sign
    hint[:, 1, 2] = y[:, 2]
    z = net.encode(torch.stack([frame, perturbed], 1).flatten(0, 1)).view(n, 2, -1)
    predicted, logit, *_ = net.decode(z, text, hint, torch.zeros_like(hint))
    # One virtual camera offset is a geometric transform, not a demonstrated command.
    # Only original contiguous windows feed the action-conditioned forward predictor.
    goal = y[:, :2]
    label = (goal.norm(dim=-1) <= NEAR).float()
    point = F.smooth_l1_loss(predicted[:, 1] / net.scale, goal / net.scale, beta=0.3)
    stop = F.binary_cross_entropy_with_logits(logit[:, 1], label)
    consistency = F.smooth_l1_loss(advance(predicted[:, 0], shift), predicted[:, 1], beta=0.13)
    return 4 * point + stop, consistency


@torch.inference_mode()
def validate(net, d, diagnose=False):
    result = evaluate(net, d, diagnose)
    ep = d.val_ids
    y = d.loc[ep].view(-1, 3)
    tokens = d.views[0, ep].flatten(0, 1)
    text = d.phrases[0, ep, 1].repeat_interleave(COUNT, 0)
    hint = torch.zeros_like(y)
    hint[:, 2] = y[:, 2]
    predictions = []
    for i in torch.arange(len(y), device=y.device).split(256):
        z = net.encode(tokens[i])[:, None]
        xy, logit, *_ = net.decode(z, text[i], hint[i, None], torch.zeros_like(hint[i, None]))
        predictions.append(torch.cat((xy[:, 0], logit), 1))
    v = torch.cat(predictions)
    error = (v[:, :2] - y[:, :2]).norm(dim=-1).view(-1, COUNT)
    result["realigned_start_m"] = float(error[:, 0].mean())
    result["off_path_m"] = float(error[:, 4:].mean())
    result["off_stop_accuracy"] = float(
        ((v[:, 2] >= 0) == (y[:, :2].norm(dim=-1) <= NEAR)).float().mean()
    )
    result["on_path"] = result["selection"]
    result["selection"] = (
        0.5 * result["on_path"] + 0.2 * result["realigned_start_m"] + 0.3 * result["off_path_m"]
    )
    return result


def train(args, d, seed, fp):
    bc = args.family == "bc"
    base = args.root / "upper" / ("center-bc" if bc else "centered") / f"wp-{seed}"
    init = load_dict(base / "best.pt")
    if digest(base / "best.pt") != json.loads((base / "selected.json").read_text())["sha256"]:
        raise ValueError("Base checkpoint differs from selection")
    torch.manual_seed(seed)
    net = MetricTransition(seed, dual=True, compass=True, centered=True).cuda()
    net.load_state_dict(init["model"])
    cfg = {k: v for k, v in init.items() if k not in ("model", "epoch", "text_fit", "mean", "std")}
    cfg.update(
        parent=digest(base / "best.pt"),
        views=fp,
        epochs=args.epochs,
        steps=args.epochs * 472,
        lr=args.lr,
        adaptation=args.family,
    )
    out = args.root / "adapt" / args.family / f"wp-{seed}"
    out.mkdir(exist_ok=True, parents=True)
    write_json(out / "config.json", cfg)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01, fused=True)
    gen = torch.Generator(device="cuda").manual_seed(6247 + seed)
    torch.manual_seed(7793 + seed)
    start = time.monotonic()
    best = float("inf")
    step = 0
    with (out / "metrics.jsonl").open("w") as log:
        for epoch in range(args.epochs + 1):
            epoch_stats = []
            if epoch:
                net.train()
                for order in epoch_batches(len(d.windows), 192, gen, d.device):
                    step += 1
                    opt.param_groups[0]["lr"] = schedule(step, cfg["steps"], cfg["lr"])
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        terms = net(*batch(d, order))
                        supervised, physical = paired_views(net, d)
                        primary = terms["supervised"] if bc else terms["loss"]
                        loss = (
                            primary
                            + 0.85 * supervised
                            + (0.0 if bc or args.family == "views" else 1.5) * physical
                        )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                    opt.step()
                    epoch_stats.append(
                        torch.stack([v.detach() for v in (loss, primary, supervised, physical)])
                    )
            stats = torch.stack(epoch_stats).mean(0).tolist() if epoch_stats else []
            val = validate(net, d)
            row = {
                "epoch": epoch,
                "seed": seed,
                "step": step,
                "val": val,
                "losses": stats,
                "seconds": time.monotonic() - start,
            }
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            print(
                seed,
                epoch,
                round(val["selection"], 5),
                round(val["off_path_m"], 5),
                round(row["seconds"], 1),
                flush=True,
            )
            if val["selection"] < best:
                best = val["selection"]
                torch.save(
                    {
                        **cfg,
                        "model": net.state_dict(),
                        "text_fit": init["text_fit"],
                        "mean": init["mean"],
                        "std": init["std"],
                        "epoch": epoch,
                    },
                    out / "best.part",
                )
                (out / "best.part").replace(out / "best.pt")
    ck = load_dict(out / "best.pt")
    net.load_state_dict(ck["model"])
    val = validate(net, d, True)
    if abs(best - val["selection"]) > 1e-5:
        raise ValueError("Reload mismatch")
    write_json(
        out / "selected.json",
        {"epoch": ck["epoch"], "seed": seed, "val": val, "sha256": digest(out / "best.pt")},
    )
    print("Selected", args.family, seed, ck["epoch"], best, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nav", type=Path, default=Path("/nav"))
    p.add_argument("--family", choices=["jepa", "bc", "views"], required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=0.00012)
    args = p.parse_args()
    nav = args.nav
    args.root = nav / "runs/dec20"
    data = prepare(
        SimpleNamespace(
            root=nav / "data/full",
            source=nav / "refs/ScaleNav",
            dual=True,
            pretrained=nav / "runs/full",
            text=nav / "runs/vla/text",
            reflected=args.root / "reflected.pt",
        )
    )
    fingerprint = load_views(data, args.root / "poses/features")
    for seed in args.seeds:
        train(args, data, seed, fingerprint)
