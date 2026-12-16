"""Fine-tune each matched JEPA variant on all released simulation training episodes."""

import argparse
import json
import time
from pathlib import Path

import torch
from cka_losses import effective_rank

from scale_nav.full_dataset import FullData, digest, epoch_batches, load_dict
from scale_nav.full_student import make_model
from scale_nav.visual_features import VARIANTS
from scripts.train_student import schedule, write_json


@torch.inference_mode()
def validate(net, data, name, diagnostics=False):
    net.eval()
    vis, lang = VARIANTS[name]
    idx = data.eval_idx
    moving = ~data.stop[idx]
    first = idx == data.starts[data.ids[idx]]
    target = data.actions[idx][moving]
    images = data.images[vis]
    language = data.texts[lang]
    cmd = data.commands[data.ids[idx]]
    prev = data.prev[idx]
    emb = torch.cat([net.projector(net.encoder(images[i])) for i in idx.split(256)])

    def predict(z, text, h):
        outs = []
        for a, b, c in zip(z.split(256), text.split(256), h.split(256), strict=True):
            mean, _, logits, _ = net._policy(a[:, None], b, net.action_encoder(c[:, None]))
            outs.append(torch.cat([mean[:, 0], logits], dim=-1))
        y = torch.cat(outs)
        return y[:, :3], y[:, 3].sigmoid()

    pred, prob = predict(emb, language[cmd], prev)
    error = (pred[moving] - target).abs()
    stop = prob >= 0.5
    tp = int((stop & ~moving).sum())
    raw = pred[moving] * data.std + data.mean
    metrics = {
        "episodes": len(data.va),
        "frames": len(idx),
        "actions": int(moving.sum()),
        "mae_m_m_rad": (error.mean(0) * data.std).tolist(),
        "normalized_mae": error.mean().item(),
        "first_normalized_mae": (pred[first] - data.actions[idx[first]]).abs().mean().item(),
        "prediction_mean": raw.mean(0).tolist(),
        "prediction_std": raw.std(0).tolist(),
        "stop_tp": tp,
        "stop_fp": int(stop.sum()) - tp,
        "stop_precision": tp / max(1, int(stop.sum())),
        "stop_recall": tp / len(data.va),
        "stop_probability_terminal": prob[~moving].mean().item(),
        "stop_probability_moving": prob[moving].mean().item(),
        "effective_rank": float(effective_rank(emb)),
        "projector_bn_max_variance": max(
            m.running_var.max().item()
            for m in net.projector.modules()
            if isinstance(m, torch.nn.BatchNorm1d)
        ),
    }
    if diagnostics:
        # Change only a single input. Replace commands with a different held-out instruction.
        unique, order = cmd.unique(sorted=True, return_inverse=True)
        if unique.numel() < 2:
            raise ValueError("Need multiple held-out instructions")
        probes = {
            "other_command": (emb, language[unique.roll(1)[order]], prev),
            "zero_history": (emb, language[cmd], (-data.mean / data.std).expand_as(prev)),
            "shift_image": (emb.roll(len(emb) // 2, 0), language[cmd], prev),
        }
        for key, args in probes.items():
            alt, _ = predict(*args)
            metrics[key + "_normalized_mae"] = (alt[moving] - target).abs().mean().item()
            metrics[key + "_delta_m_m_rad"] = (
                (alt[moving] - pred[moving]).abs().mean(0) * data.std
            ).tolist()
        seen = torch.isin(cmd[moving], data.commands[data.train_ids])
        for key, mask in (("seen", seen), ("unseen", ~seen)):
            metrics[key + "_command_actions"] = int(mask.sum())
            metrics[key + "_command_mae"] = error[mask].mean().item()
        metrics["repeat_previous_mae"] = (prev[moving] - target).abs().mean().item()
        metrics["always_zero_mae"] = (-data.mean / data.std - target).abs().mean().item()
        frame_error = error.mean(1)
        sums = torch.zeros(len(data.rows), device=data.device)
        sums.index_add_(0, data.ids[idx[moving]], frame_error)
        counts = data.lengths - 1
        scenes = {}
        for row, score in zip(data.va, (sums / counts)[data.val_ids].tolist(), strict=True):
            scenes.setdefault(row["group"], []).append(score)
        metrics["scene_episode_mae"] = {s: sum(xs) / len(xs) for s, xs in scenes.items()}
    return metrics


def save(path, net, data, language, name, seed, epoch):
    stage = path.with_suffix(".partial")
    torch.save(
        {
            "variant": name,
            "seed": seed,
            "epoch": epoch,
            "model": net.state_dict(),
            "kind": net.kind,
            "mean": data.mean,
            "std": data.std,
            "text_fit": data.fits[language],
        },
        stage,
    )
    stage.replace(path)


def run(args, data, name, seed, control=None):
    label = name if control is None else control
    if control and name != "nav0":
        raise ValueError("Simulation-only controls are defined for nav0")
    kind = "bc" if control == "sim-bc" else "jepa"
    dest = args.output / f"{label}-{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    source = args.output / f"{name}-{seed}" / "pretrain.pt"
    if (dest / "selected.json").exists():
        print("Already trained", dest, flush=True)
        return
    _, lang = VARIANTS[name]
    pre = load_dict(source)
    assert pre["config"]["seed"] == seed and pre["config"]["name"] == name
    data.bind_text(lang, pre["text_fit"])
    if any(not torch.equal(data.fits[lang][k].cpu(), x) for k, x in pre["text_fit"].items()):
        raise ValueError("Inconsistent training text transformation")
    net = make_model(name, seed, kind).cuda()
    if control is None:
        for k, weights in pre["modules"].items():
            getattr(net, k).load_state_dict(weights)
    gen = torch.Generator(device="cuda").manual_seed(2345 + seed)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.001, fused=True)
    steps = (len(data.windows) + args.batch - 1) // args.batch
    total = steps * args.epochs
    config = {
        "variant": name,
        "seed": seed,
        "encoders": list(VARIANTS[name]),
        "frozen": True,
        "train_episodes": len(data.tr),
        "validation_episodes": len(data.va),
        "windows": len(data.windows),
        "train_scenes": len({r["group"] for r in data.tr}),
        "validation_scenes": len({r["group"] for r in data.va}),
        "trainable": sum(p.numel() for p in net.parameters() if p.requires_grad),
        "pretrain_sha256": digest(source) if control is None else None,
        "control": control,
        "kind": kind,
        "feature_manifest_sha256": data.sha,
        "labels_sha256": digest(data.root / "pack" / "labels.npz"),
        "text_sha256": digest(data.root / "text" / f"simulation-{lang}.pt"),
        "lr": args.lr,
        "batch": args.batch,
        "epochs": args.epochs,
        "steps": total,
        "weight_decay": 0.001,
        "pos_weight": data.pos_weight,
        "selection": "minimum validation normalized_mae",
    }
    write_json(dest / "config.json", config)
    best = float("inf")
    step = 0
    t = time.monotonic()
    with (dest / "metrics.jsonl").open("w") as f:
        for epoch in range(1, args.epochs + 1):
            net.train()
            logs = []
            for order in epoch_batches(len(data.windows), args.batch, gen, data.device):
                step += 1
                opt.param_groups[0]["lr"] = schedule(step, total, args.lr)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    result = net(*data.simulation(name, order))
                result["loss"].backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    net.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                keys = [k for k in result if k.endswith("loss")]
                logs.append(torch.stack([result[k].detach() for k in keys] + [norm.detach()]))
                if step in (1, 100):
                    print(
                        label,
                        seed,
                        "step",
                        step,
                        "loss",
                        float(result["loss"].detach()),
                        "seconds",
                        time.monotonic() - t,
                        flush=True,
                    )
            means = torch.stack(logs).mean(0).tolist()
            metrics = validate(net, data, name)
            info = {
                "epoch": epoch,
                "step": step,
                "seconds": time.monotonic() - t,
                "train": dict(zip([*keys, "gradient"], means, strict=True)),
                "val": metrics,
            }
            f.write(json.dumps(info, allow_nan=False) + "\n")
            f.flush()
            print(
                label,
                seed,
                "epoch",
                epoch,
                "step",
                step,
                "loss",
                round(means[0], 4),
                "val",
                round(metrics["normalized_mae"], 5),
                "seconds",
                round(info["seconds"], 2),
                flush=True,
            )
            if metrics["normalized_mae"] < best:
                best = metrics["normalized_mae"]
                save(dest / "best.pt", net, data, lang, name, seed, epoch)
    assert step == total
    save(dest / "last.pt", net, data, lang, name, seed, args.epochs)
    ckpt = load_dict(dest / "best.pt")
    net.load_state_dict(ckpt["model"])
    metrics = validate(net, data, name, diagnostics=True)
    assert abs(metrics["normalized_mae"] - best) < 1.0e-5
    write_json(
        dest / "selected.partial",
        {
            "variant": name,
            "label": label,
            "seed": seed,
            "epoch": ckpt["epoch"],
            "sha256": digest(dest / "best.pt"),
            "seconds": time.monotonic() - t,
            "val": metrics,
        },
    )
    (dest / "selected.partial").replace(dest / "selected.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "root", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument(
        "--variants", nargs="+", choices=[*VARIANTS, "sim-bc", "sim-jepa"], required=True
    )
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--follow", action="store_true")
    args = p.parse_args()
    pairs = [(v, None) if v in VARIANTS else ("nav0", v) for v in args.variants]
    data = FullData(
        args.root, args.source, "simulation", [name for name, _ in pairs], follow=args.follow
    )
    for seed in args.seeds:
        for name, control in pairs:
            run(args, data, name, seed, control)
