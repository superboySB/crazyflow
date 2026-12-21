"""Fit and select single-view metric transition policies on the demonstration split."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from scale_nav.data import habitat_yaw, load_episodes
from scale_nav.full_dataset import FullData, digest, epoch_batches, load_dict
from scale_nav.full_student import transform_text
from scale_nav.image_goal import reverse_action
from scale_nav.metric_transition import MetricTransition
from scale_nav.transition import advance
from scale_nav.waypoint import NEAR, directional_hint
from scripts.cache_reflected_text import reflect
from scripts.train_student import schedule, write_json
from scripts.train_transition import bind, bind_motion, lookahead


def prepare(args, device="cuda"):
    data = FullData(
        args.root,
        args.source,
        "simulation",
        ["sig-umt", "nav3"] if args.dual else ["sig-umt"],
        device=device,
    )
    eps = load_episodes(data.source, instructions="diverse")
    if getattr(args, "short_routes", False):
        from scripts.short_routes import restrict

        if not args.siglip_text:
            raise ValueError("Short-route training needs the independent SigLIP text cache")
        restrict(data, eps)
    data.yaw = torch.as_tensor(
        np.concatenate([habitat_yaw(e.quats)[0] - habitat_yaw(e.quats) for e in eps]),
        dtype=torch.float32,
        device=data.device,
    )
    if getattr(args, "siglip_text", None):
        bind_motion(data, eps)
        sig = load_dict(args.siglip_text)
        names = [[e["instruction"], ep.instruction] for e, ep in zip(data.rows, eps, strict=True)]
        flipped = torch.tensor(
            [[directional_hint(reflect(s)) for s in pair] for pair in names], device=data.device
        )
        data.hints = torch.stack([data.hints, flipped])
        data.phrases = F.normalize(
            torch.stack(
                [
                    sig[reflect(t) if flip else t]
                    for flip in [False, True]
                    for pair in names
                    for t in pair
                ]
            )
            .to(data.device)
            .view(2, len(eps), 2, 768),
            dim=-1,
        )
        data.fits["siglip"] = {
            "center": torch.zeros(768, device=data.device),
            "directions": torch.eye(768, device=data.device),
        }

    else:
        init = load_dict(args.pretrained / "sig-umt-0" / "pretrain.pt")
        data.bind_text("umt5", init["text_fit"])
        bind(data, args.text)
        captions = load_dict(args.reflected)
        mirrored = [
            [reflect(data.rows[i]["instruction"]), reflect(eps[i].instruction)] for i in data.train
        ]
        raw = torch.stack([captions[line] for pair in mirrored for line in pair]).to(data.device)
        phrases = data.phrases.clone()
        phrases[data.train_ids] = transform_text(raw, data.fits["umt5"]).view(
            len(data.train), 2, 768
        )
        hints = data.hints.clone()
        hints[data.train_ids] = torch.tensor(
            [[directional_hint(s) for s in pair] for pair in mirrored], device=data.device
        )
        data.phrases = torch.stack([data.phrases, phrases])
        data.hints = torch.stack([data.hints, hints])
    folder = data.root / "mirror" / "simulation"
    meta = json.loads((folder / "manifest.json").read_text())
    if meta.pop("transform", None) != "horizontal_flip" or meta != json.loads(
        (data.root / "features" / "simulation" / "manifest.json").read_text()
    ):
        raise ValueError("Misaligned reflected frames")
    data.mirror_sha = digest(folder / "manifest.json")
    n = len(data.ids)
    data.x = torch.empty((2 * n, 17, 768 * len(data.images)), device=data.device, dtype=torch.half)
    keys = ["siglip", "dinov2"][: len(data.images)]
    for j, k in enumerate(keys):
        data.x[:n, :, 768 * j : 768 * (j + 1)] = data.images[k]
    data.images.clear()
    start = 0
    for i in range(len(meta["blocks"])):
        blob = load_dict(folder / f"batch-{i:04d}.pt")
        end = start + blob["frames"]
        if blob["fingerprint"] != data.mirror_sha or blob["first"] != start:
            raise ValueError("Invalid reflected block")
        data.x[n + start : n + end] = torch.cat([blob[k] for k in keys], -1).to(data.device)
        start = end
    if start != n:
        raise ValueError("Missing images")
    data.physical = data.actions * data.std + data.mean
    return data


def cues(hint, yaw):
    return torch.cat((hint[:, None].expand(-1, yaw.shape[1], -1), yaw[..., None]), -1)


def combine(a, b):
    """Compose two body-frame translations and clockwise rotations, in execution order."""
    x, y, angle = a.unbind(-1)
    u, v, turn = b.unbind(-1)
    c, s = angle.cos(), angle.sin()
    return torch.stack((x + c * u - s * v, y + s * u + c * v, angle + turn), -1)


def variable_step(idx, end, physical, double):
    """Use a two-step transition only if all three transitions fit this episode."""
    stride = 1 + (double & (idx[:, 0] + 6 <= end)).long()
    frames = idx[:, :1] + (idx - idx[:, :1]) * stride[:, None]
    start = frames[:, :-1]
    a = physical[start]
    b = physical[start + stride[:, None] - 1]
    move = torch.where((stride == 2)[:, None, None], combine(a, b), a)
    future = torch.minimum(frames[:, 0] + 5 * stride, end)
    return frames, move, future


def batch(d, order, *, multirate=False):
    idx = d.windows[order]
    ep = d.ids[idx[:, 0]]
    flip, variant = torch.randint(2, (2, len(ep)), device=d.device)
    text, hint = d.phrases[flip, ep, variant], d.hints[flip, ep, variant]
    sign = 1.0 - 2.0 * flip
    side = sign[:, None]
    axes = torch.stack([torch.ones_like(sign), sign, sign], 1)[:, None]
    start = d.starts[ep]
    end = start + d.lengths[ep] - 1
    middle = torch.floor(torch.rand(len(ep), device=d.device) * (d.lengths[ep] - 1)).long() + start
    late = (end - torch.randint(0, 10, ep.shape, device=d.device)).maximum(middle)
    anchor = torch.stack((start, middle, late), 1)
    offset = flip * len(d.ids)
    if multirate:
        double = torch.rand(len(order), device=d.device) < 0.5
        idx, move, future = variable_step(idx, end, d.physical, double)
    else:
        move, future = d.physical[idx[:, :-1]], lookahead(d, idx, ep)
    u = move * axes
    past = (d.prev[idx] * d.std + d.mean) * axes
    return (
        d.x[idx + offset[:, None]],
        d.x[future + offset],
        text,
        cues(hint, d.yaw[idx] * side),
        (past - d.mean) / d.std,
        (u - d.mean) / d.std,
        (reverse_action(u) - d.mean) / d.std,
        d.goal[idx] * axes[..., :2],
        u,
        d.x[anchor + offset[:, None]],
        cues(hint, d.yaw[anchor] * side),
        d.goal[anchor] * axes[..., :2],
    )


@torch.inference_mode()
def evaluate(model, d, diagnose=False):
    model.eval()
    idx = d.eval_idx
    ids = d.ids[idx]
    first = idx == d.starts[ids]
    z = torch.cat([model.encode(d.x[j]) for j in idx.split(512)])

    def predict(ep):
        results = []
        for j in torch.arange(len(idx), device=d.device).split(512):
            hints = cues(d.hints[0, ep[j], 1], d.yaw[idx[j], None])
            results.append(
                model.decode(z[j, None], d.phrases[0, ep[j], 1], hints, d.prev[idx[j], None])[:3]
            )
        return [torch.cat(a).squeeze(1) for a in zip(*results, strict=True)]

    pred, logits, m = predict(ids)
    target = d.goal[idx]
    near = target.norm(dim=-1) <= NEAR
    error = (pred - target).norm(dim=-1)
    tp = ((logits >= 0) & near).sum()
    k = torch.where(~d.stop[idx])[0]
    a = d.actions[idx[k]]

    def mse(u):
        forecasts = torch.cat(
            [
                model.forecast(z[i, None], model.action_encoder(x[:, None]))[:, 0]
                for i, x in zip(k.split(512), u.split(512), strict=True)
            ]
        )
        return F.mse_loss(forecasts, z[k + 1])

    move = advance(pred[k], d.physical[idx[k]])
    v = {
        "frames": len(idx),
        "episodes": int(first.sum()),
        "pairs": len(k),
        "mean_error_m": float(error.mean()),
        "start_error_m": float(error[first].mean()),
        "near_error_m": float(error[near].mean()),
        "drift_m": float((move - pred[k + 1]).norm(dim=-1).mean()),
        "start_degrees": float(
            F.cosine_similarity(pred[first], target[first]).clamp(-1, 1).acos().mean()
            * 180
            / math.pi
        ),
        "stop_precision": float(tp / (logits >= 0).sum().clamp_min(1)),
        "stop_recall": float(tp / near.sum()),
    }
    v["selection"] = 0.5 * v["mean_error_m"] + 0.3 * v["start_error_m"] + 0.2 * v["near_error_m"]
    if diagnose:
        swapped, _, _ = predict(d.val_ids.roll(1)[torch.searchsorted(d.val_ids, ids)])
        v.update(
            shuffled_start_error_m=float((swapped[first] - target[first]).norm(dim=-1).mean()),
            next_mse=float(mse(a)),
            shuffled_mse=float(mse(a.roll(len(k) // 2, 0))),
            copy_mse=float(F.mse_loss(z[k], z[k + 1])),
            tangent_cos=float(F.cosine_similarity(m[k], z[k + 1] - z[k]).mean()),
        )
    return v


def run(args, data, seed):
    dest = args.output / f"wp-{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    net = MetricTransition(
        seed,
        dual=args.dual,
        compass=args.compass,
        centered=args.centered,
        columns=args.columns,
        dropout=args.dropout,
    ).cuda()
    if args.centered:
        train_phrases = data.phrases[:, data.train_ids].reshape(-1, 768)
        net.tangent_head.e_mean.copy_(F.normalize(train_phrases.float(), dim=-1).mean(0))
    steps = math.ceil(len(data.windows) / args.batch)
    config = {
        "kind": "metric_bc" if args.supervised_only else "metric_jepa",
        "seed": seed,
        "compass": args.compass,
        "dual": args.dual,
        "lr": args.lr,
        "batch": args.batch,
        "epochs": args.epochs,
        "steps": steps * args.epochs,
        "trainable": sum(p.numel() for p in net.parameters()),
        "features": data.sha,
        "mirror": data.mirror_sha,
        "labels": digest(data.root / "pack" / "labels.npz"),
    }
    if hasattr(data, "short"):
        config["short_routes"] = data.short
    if not args.siglip_text:
        config.update(
            reflected=digest(args.reflected),
            pretrain_text=digest(args.pretrained / "sig-umt-0" / "pretrain.pt"),
            diverse=digest(args.text / "diverse-umt5.pt"),
        )
    if args.centered:
        config["centered"] = True
    if args.siglip_text:
        config["siglip_text"] = digest(args.siglip_text)
    if args.multirate:
        config["multirate"] = True
    if args.columns:
        config.update(columns=True, dropout=args.dropout)
    if (dest / "selected.json").exists():
        previous = json.loads((dest / "config.json").read_text())
        if args.siglip_text:
            # Early SigLIP runs recorded unused UMT5 cache hashes.
            for field in ("reflected", "pretrain_text", "diverse"):
                previous.pop(field, None)
        if (
            previous != config
            or digest(dest / "best.pt")
            != json.loads((dest / "selected.json").read_text())["sha256"]
        ):
            raise ValueError("Incompatible existing run")
        return
    write_json(dest / "config.json", config)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01, fused=True)
    gen = torch.Generator(device="cuda").manual_seed(2345 + seed)
    best = float("inf")
    t = time.monotonic()
    step = 0
    with (dest / "metrics.jsonl").open("w") as log:
        for epoch in range(1, args.epochs + 1):
            net.train()
            history = []
            for order in epoch_batches(len(data.windows), args.batch, gen, data.device):
                step += 1
                opt.param_groups[0]["lr"] = schedule(step, config["steps"], args.lr)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    terms = net(*batch(data, order, multirate=args.multirate))
                if args.supervised_only:
                    terms["loss"] = terms["supervised"]
                terms["loss"].backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    net.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                history.append(torch.stack([v.detach() for v in terms.values()] + [norm]))
                if step in (1, 100):
                    print(
                        seed, step, round(time.monotonic() - t, 2), history[-1].tolist(), flush=True
                    )
            val = evaluate(net, data)
            stats = dict(zip([*terms, "grad"], torch.stack(history).mean(0).tolist(), strict=True))
            record = {
                "epoch": epoch,
                "step": step,
                "seed": seed,
                "val": val,
                "train": stats,
                "seconds": time.monotonic() - t,
            }
            print(json.dumps(record, allow_nan=False), file=log, flush=True)
            print(epoch, val, record["seconds"], flush=True)
            if val["selection"] < best:
                best = val["selection"]
                torch.save(
                    {
                        **config,
                        "epoch": epoch,
                        "model": net.state_dict(),
                        "mean": data.mean,
                        "std": data.std,
                        "text_fit": data.fits["siglip" if args.siglip_text else "umt5"],
                    },
                    dest / "best.part",
                )
                (dest / "best.part").replace(dest / "best.pt")
    ck = load_dict(dest / "best.pt")
    net.load_state_dict(ck["model"])
    val = evaluate(net, data, True)
    if abs(val["selection"] - best) > 1e-5:
        raise ValueError("Checkpoint mismatch")
    write_json(
        dest / "selected.json",
        {"seed": seed, "epoch": ck["epoch"], "sha256": digest(dest / "best.pt"), "val": val},
    )
    print("Selected", seed, ck["epoch"], val, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("pretrained", "text", "reflected"):
        p.add_argument("--" + key, type=Path)
    for key in ("root", "source", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--short-routes", action="store_true")
    p.add_argument("--dual", action="store_true")
    p.add_argument("--compass", action="store_true")
    p.add_argument("--centered", action="store_true")
    p.add_argument("--supervised-only", action="store_true")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch", type=int, default=192)
    p.add_argument("--lr", type=float, default=0.00035)
    p.add_argument("--siglip-text", type=Path)
    p.add_argument("--columns", action="store_true")
    p.add_argument("--multirate", action="store_true")
    p.add_argument("--dropout", type=float, default=0.15)
    args = p.parse_args()
    if not args.siglip_text and not all((args.text, args.pretrained, args.reflected)):
        p.error("Provide --siglip-text or all three UMT5 cache paths")
    data = prepare(args)
    for seed in args.seeds:
        run(args, data, seed)
