"""Train single-camera policies from demonstration end frames without text features."""

import argparse
import json
import time
from pathlib import Path

import torch

from scale_nav.full_dataset import FullData, digest, epoch_batches, load_dict
from scale_nav.image_goal import make_model, reverse_action
from scale_nav.visual_features import VARIANTS, WIDTH
from scripts.train_student import schedule, write_json


def end_frames(data, idx):
    ids = data.ids[idx]
    return data.starts[ids] + data.lengths[ids] - 1


def history_batch(data, visual, order):
    idx = data.windows[order]
    goal = end_frames(data, idx[:, 0])
    return (
        data.images[visual][idx],
        data.images[visual][goal],
        data.prev[idx],
        data.actions[idx],
        data.stop[idx],
        data.inverse[idx[:, :-1]],
        data.pos_weight,
    )


@torch.inference_mode()
def evaluate(net, data, variant, *, train=False, diagnose=False):
    net.eval()
    idx = torch.where(torch.isin(data.ids, data.train_ids))[0] if train else data.eval_idx
    stop = data.stop[idx]
    moving = ~stop
    first = idx == data.starts[data.ids[idx]]
    images = data.images[variant]
    goals = end_frames(data, idx)
    prev = data.prev[idx]
    target = data.actions[idx]

    def predict(goal, history):
        out = [
            net.act(images[i], images[g], p)
            for i, g, p in zip(idx.split(512), goal.split(512), history.split(512), strict=True)
        ]
        return torch.cat([v[0] for v in out]), torch.cat([v[1] for v in out]).sigmoid()

    pred, prob = predict(goals, prev)
    error = (pred - target).abs()
    tp = int(((prob >= 0.5) & stop).sum())
    metrics = {
        "episodes": int(stop.sum()),
        "actions": int(moving.sum()),
        "normalized_mae": error[moving].mean().item(),
        "first_normalized_mae": error[first].mean().item(),
        "mae_m_m_rad": (error[moving].mean(0) * data.std).tolist(),
        "stop_precision": tp / max(int((prob >= 0.5).sum()), 1),
        "stop_recall": tp / int(stop.sum()),
        "stop_prob_terminal": prob[stop].mean().item(),
        "stop_prob_moving": prob[moving].mean().item(),
    }
    if diagnose:
        # Compare alternate images only in the same validation scene, skipping singleton scenes.
        groups = {}
        for i, r in zip(data.val, data.va, strict=True):
            groups.setdefault(r["group"], []).append(i)
        swap = torch.arange(len(data.rows), device=data.device)
        for ids in groups.values():
            swap[ids] = torch.tensor(ids[1:] + ids[:1], device=data.device)
        other = swap[data.ids[idx]]
        shuffled = data.starts[other] + data.lengths[other] - 1
        selected = moving & (shuffled != goals)
        alt, p_alt = predict(shuffled, prev)
        unchanged, p_nogoal = predict(idx, prev)
        zero, _ = predict(goals, (-data.mean / data.std).expand_as(prev))
        metrics.update(
            swap_actions=int(selected.sum()),
            original_mae_on_swappable=error[selected].mean().item(),
            swapped_goal_mae=(alt[selected] - target[selected]).abs().mean().item(),
            swapped_goal_prediction_change=(alt[selected] - pred[selected]).abs().mean().item(),
            swapped_goal_stop_change=(p_alt[selected] - prob[selected]).abs().mean().item(),
            current_as_goal_mae=(unchanged[moving] - target[moving]).abs().mean().item(),
            current_as_goal_stop=p_nogoal[moving].mean().item(),
            zero_history_mae=(zero[moving] - target[moving]).abs().mean().item(),
            zero_history_prediction_change=(zero[moving] - pred[moving]).abs().mean().item(),
        )
    return metrics


def save(path, net, data, variant, seed, epoch):
    tmp = path.with_suffix(".partial")
    torch.save(
        {
            "variant": variant,
            "seed": seed,
            "epoch": epoch,
            "model": net.state_dict(),
            "kind": "visual_intact",
            "mean": data.mean,
            "std": data.std,
        },
        tmp,
    )
    tmp.replace(path)


def train(args, data, variant, seed):
    name = f"{variant}-{seed}"
    dest = args.output / name
    dest.mkdir(exist_ok=True, parents=True)
    steps = (len(data.windows) + args.batch - 1) // args.batch
    total = args.epochs * steps
    net = make_model(variant, seed).cuda()
    config = {
        "variant": variant,
        "seed": seed,
        "kind": "visual_intact",
        "epochs": args.epochs,
        "steps": total,
        "batch": args.batch,
        "lr": args.lr,
        "weight_decay": 0.001,
        "pos_weight": data.pos_weight,
        "train_scenes": len({r["group"] for r in data.tr}),
        "val_scenes": len({r["group"] for r in data.va}),
        "train_episodes": len(data.tr),
        "val_episodes": len(data.va),
        "windows": len(data.windows),
        "feature_manifest_sha256": data.sha,
        "labels_sha256": digest(args.root / "pack" / "labels.npz"),
        "trainable": sum(p.numel() for p in net.parameters() if p.requires_grad),
        "target": "single_final_frame",
        "selection": "min_validation_normalized_mae",
        "text_input": False,
        "internet_pretraining": False,
        "reverse_loss_weight": 0.35,
    }
    if (dest / "selected.json").is_file():
        existing = json.loads((dest / "selected.json").read_text())
        if config != json.loads((dest / "config.json").read_text()) or existing["sha256"] != digest(
            dest / "best.pt"
        ):
            raise ValueError(f"Different run already exists at {dest}")
        print("Already complete", name, flush=True)
        return
    write_json(dest / "config.json", config)
    generator = torch.Generator(device=data.device).manual_seed(2345 + seed)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.001, fused=True)
    best = float("inf")
    step = 0
    start = time.monotonic()
    with (dest / "metrics.jsonl").open("w") as f:
        for epoch in range(1, args.epochs + 1):
            net.train()
            logs = []
            for order in epoch_batches(len(data.windows), args.batch, generator, data.device):
                step += 1
                opt.param_groups[0]["lr"] = schedule(step, total, args.lr)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    result = net(*history_batch(data, variant, order))
                result["loss"].backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    net.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                logs.append(torch.stack([x.detach() for x in result.values()] + [norm]))
                if step in (1, 100):
                    print(
                        name,
                        step,
                        logs[-1].tolist(),
                        "seconds",
                        round(time.monotonic() - start, 1),
                        flush=True,
                    )
            sub = evaluate(net, data, variant)
            loss = dict(zip([*result, "grad"], torch.stack(logs).mean(0).tolist(), strict=True))
            row = {
                "epoch": epoch,
                "step": step,
                "train": loss,
                "val": sub,
                "seconds": time.monotonic() - start,
            }
            f.write(json.dumps(row, allow_nan=False) + "\n")
            f.flush()
            print(
                name,
                epoch,
                step,
                round(loss["loss"], 4),
                "mae",
                round(sub["normalized_mae"], 5),
                "stop",
                round(sub["stop_precision"], 4),
                round(sub["stop_recall"], 4),
                "s",
                round(row["seconds"], 1),
                flush=True,
            )
            if sub["normalized_mae"] < best:
                best = sub["normalized_mae"]
                save(dest / "best.pt", net, data, variant, seed, epoch)
    assert step == total
    save(dest / "last.pt", net, data, variant, seed, args.epochs)
    ckpt = load_dict(dest / "best.pt")
    net.load_state_dict(ckpt["model"])
    val = evaluate(net, data, variant, diagnose=True)
    if abs(val["normalized_mae"] - best) > 1.0e-5:
        raise ValueError("Checkpoint selection mismatch")
    tr = evaluate(net, data, variant, train=True)
    write_json(
        dest / "selected.partial",
        {
            "variant": variant,
            "label": variant,
            "seed": seed,
            "epoch": ckpt["epoch"],
            "train": tr,
            "val": val,
            "sha256": digest(dest / "best.pt"),
            "seconds": time.monotonic() - start,
        },
    )
    (dest / "selected.partial").replace(dest / "selected.json")
    print(name, "done", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "source", "output"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--runs", nargs="+", required=True, help="Each VARIANT-SEED, e.g. dinov2-0")
    p.add_argument("--lr", type=float, default=0.0003)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch", type=int, default=128)
    args = p.parse_args()
    runs = [v.rsplit("-", 1) for v in args.runs]
    if not all(v in WIDTH and int(seed) >= 0 for v, seed in runs):
        raise ValueError("Invalid run")
    # FullData uses variant names to choose frozen tokens, no text caches are opened.
    keys = [next(k for k, (trunk, _) in VARIANTS.items() if trunk == v) for v, _ in runs]
    data = FullData(args.root, args.source, "simulation", keys)
    data.inverse = (reverse_action(data.actions * data.std + data.mean) - data.mean) / data.std
    for v, seed in runs:
        train(args, data, v, int(seed))
