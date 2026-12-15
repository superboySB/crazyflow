"""Train or overfit a NAV0 student. All data fits on one accelerator."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from cka_losses import effective_rank

from scale_nav.short_vln import WINDOW, windows
from scale_nav.student_model import Student


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


class Dataset:
    def __init__(self, root, language, device, overfit=False):
        manifest = json.loads((root / "manifest.json").read_text())
        rows = manifest["episodes"]
        train = [e for e in rows if e["split"] == "train"]
        valid = [e for e in rows if e["split"] == "val"]
        if not train or not valid or {e["scene"] for e in train} & {e["scene"] for e in valid}:
            raise ValueError("Missing or overlapping splits")
        if overfit:
            train = valid = train[:4]
        self.train, self.valid = train, valid
        self.device = device
        self.windows = torch.as_tensor(windows(train), device=device)
        self.rgb = torch.from_numpy(np.load(root / "rgb.npy", mmap_mode="c")).to(device)
        cache = torch.load(language, map_location="cpu", weights_only=True)
        embeddings = torch.stack([cache[e["instruction"]] for e in rows])
        if embeddings.shape != (len(rows), 768) or not embeddings.isfinite().all():
            raise ValueError("Invalid SigLIP cache")
        self.text = embeddings.to(device)
        ids = np.full(len(self.rgb), -1, dtype=np.int64)
        with np.load(root / "labels.npz") as labels:
            prev, action, stop = (labels[key] for key in ("prev", "action", "stop"))
            for i, e in enumerate(rows):
                a, b = e["start"], e["start"] + e["frames"]
                if (ids[a:b] != -1).any() or not stop[b - 1] or stop[a : b - 1].any():
                    raise ValueError("Invalid boundaries")
                if prev[a].any() or not np.array_equal(prev[a + 1 : b], action[a : b - 1]):
                    raise ValueError("Invalid previous command")
                ids[a:b] = i
            if (ids < 0).any():
                raise ValueError("Unindexed observations")
            # Exactly once per *physical* action, independent of window overlap.
            selected = np.concatenate(
                [action[e["start"] : e["start"] + e["frames"] - 1] for e in train]
            )
            self.mean = torch.as_tensor(selected.mean(0), device=device)
            self.std = torch.as_tensor(selected.std(0).clip(min=1e-6), device=device)
            self.stop = torch.as_tensor(stop, device=device)
            self.action = (torch.as_tensor(action, device=device) - self.mean) / self.std
            self.prev = (torch.as_tensor(prev, device=device) - self.mean) / self.std
        self.ids = torch.as_tensor(ids, device=device)
        self.pos_weight = self.windows.numel() / len(train) - 1

    def batch(self, idx):
        stop = self.stop[idx]
        return (
            self.rgb[idx],
            self.text[self.ids[idx[:, 0]]],
            self.prev[idx],
            self.action[idx],
            ~stop,
            stop.float(),
            self.pos_weight,
        )


@torch.no_grad()
def evaluate(model, data, rows):
    """Visit every frame once in eval mode with the same actor as closed loop."""
    model.eval()
    indices = torch.cat(
        [torch.arange(e["start"], e["start"] + e["frames"], device=data.device) for e in rows]
    )
    representations, outputs, logits = [], [], []
    for idx in indices.split(128):
        rgb = data.rgb[idx]
        z = model.projector(model.encoder(rgb))
        representations.append(z)
        mu, stop = model.act(rgb, data.text[data.ids[idx]], data.prev[idx])
        outputs.append(mu)
        logits.append(stop)
    z = torch.cat(representations)
    mask = ~data.stop[indices]
    predicted = torch.cat(outputs)[mask]
    err = (predicted - data.action[indices][mask]).abs().mean(0)
    raw = predicted * data.std + data.mean
    prob = torch.cat(logits).sigmoid()
    positives = prob >= 0.5
    tp = int((positives & ~mask).sum())
    return {
        "episodes": len(rows),
        "frames": len(mask),
        "actions": int(mask.sum()),
        "mae_m_m_rad": (err * data.std).tolist(),
        "normalized_mae": err.mean().item(),
        "prediction_mean": raw.mean(0).tolist(),
        "prediction_std": raw.std(0).tolist(),
        "stop_tp": tp,
        "stop_fp": int(positives.sum()) - tp,
        "stop_precision": tp / max(1, int(positives.sum())),
        "stop_recall": tp / len(rows),
        "stop_probability_terminal": prob[~mask].mean().item(),
        "stop_probability_moving": prob[mask].mean().item(),
        "effective_rank": effective_rank(z),
        "projector_bn_max_variance": max(
            m.running_var.max().item()
            for m in model.projector.modules()
            if isinstance(m, torch.nn.BatchNorm1d)
        ),
    }


def write_json(path, value):
    path.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")


def save(path, model, data, step):
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "kind": model.kind,
            "step": step,
            "model": model.state_dict(),
            "mean": data.mean.tolist(),
            "std": data.std.tolist(),
        },
        tmp,
    )
    tmp.replace(path)


def schedule(step, total, base):
    warmup = min(25, max(1, total // 10))
    if step <= warmup:
        return base * step / warmup
    ratio = (step - warmup) / (total - warmup)
    return base * (0.1 + 0.45 * (1 + math.cos(math.pi * ratio)))


def train(args):
    if min(args.steps, args.batch_size, args.interval) < 1:
        raise ValueError("Positive steps, batch-size and interval required")
    torch.manual_seed(args.seed)
    generator = torch.Generator(device="cuda").manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    args.output.mkdir(exist_ok=False, parents=True)
    augmentation = torch.Generator(device="cuda").manual_seed(args.seed + 1009)
    if not 0 <= args.history_dropout <= 1 or not 0 <= args.history_noise < math.inf:
        raise ValueError("Invalid command-history augmentation")
    data = Dataset(args.data, args.language, "cuda", args.overfit)
    model = Student(args.kind, args.backbone).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    scenes = sorted({e["scene"] for e in data.valid})
    config = {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "steps_per_window": WINDOW - 1,
        "window_frames": WINDOW,
        "window_count": len(data.windows),
        "train_episodes": len(data.train),
        "train_scenes": len({e["scene"] for e in data.train}),
        "eval_episodes": len(data.valid),
        "eval_scenes": scenes,
        "evaluation_split": "train_debug" if args.overfit else "val",
        "amp": "bf16",
        "weight_decay": 1e-3,
        "grad_clip": 1.0,
        "stop_backprop_to_encoder": False,
        "pos_weight": data.pos_weight,
        "action_mean": data.mean.tolist(),
        "action_std": data.std.tolist(),
        "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "manifest_sha256": sha256(args.data / "manifest.json"),
        "language_sha256": sha256(args.language),
        "backbone_sha256": sha256(args.backbone),
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
    }
    write_json(args.output / "config.json", config)
    print(json.dumps(config), flush=True)
    best = None
    sums = {}
    start = time.monotonic()
    count = 0
    with (args.output / "metrics.jsonl").open("w") as log:
        for step in range(1, args.steps + 1):
            model.train()
            lr = schedule(step, args.steps, args.lr)
            optimizer.param_groups[0]["lr"] = lr
            batch = torch.randint(
                len(data.windows), (args.batch_size,), generator=generator, device="cuda"
            )
            optimizer.zero_grad(set_to_none=True)
            inputs = list(data.batch(data.windows[batch]))
            # Perturb only the actor history. Targets and dynamics conditioning stay clean.
            history = inputs[2]
            if args.history_noise:
                noise = torch.randn(history.shape, device=history.device, generator=augmentation)
                history = history + args.history_noise * noise
            if args.history_dropout:
                draws = torch.rand(
                    (*history.shape[:-1], 1), device=history.device, generator=augmentation
                )
                history = torch.where(draws < args.history_dropout, -data.mean / data.std, history)
            inputs[2] = history
            with torch.autocast("cuda", dtype=torch.bfloat16):
                result = model(*inputs)
            result["loss"].backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            count += 1
            for k, val in {**result, "grad_norm": norm}.items():
                if val.ndim == 0:
                    sums[k] = sums.get(k, 0) + val.detach()
            if step % args.interval and step != args.steps and step != 1:
                continue
            metrics = evaluate(model, data, data.valid)
            row = {
                "step": step,
                "lr": lr,
                "train": {k: v.item() / count for k, v in sums.items()},
                "evaluation": metrics,
                "seconds": time.monotonic() - start,
                "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
            }
            if len(scenes) > 1:
                row["per_scene"] = {
                    s: evaluate(model, data, [e for e in data.valid if e["scene"] == s])
                    for s in scenes
                }
            sums, count = {}, 0
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            print(
                step,
                round(row["train"]["loss"], 4),
                metrics["mae_m_m_rad"],
                round(metrics["effective_rank"], 2),
                round(row["seconds"], 2),
                flush=True,
            )
            if best is None or metrics["normalized_mae"] < best["evaluation"]["normalized_mae"]:
                best = row
                save(args.output / "best.pt", model, data, step)
                write_json(args.output / "best.json", row)
    save(args.output / "last.pt", model, data, args.steps)
    write_json(args.output / "last.json", row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "language", "backbone", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--kind", choices=("bc", "jepa"), required=True)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--interval", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--history-noise",
        type=float,
        default=0.0,
        help="Training-only noise std in normalized units",
    )
    parser.add_argument(
        "--history-dropout",
        type=float,
        default=0.0,
        help="Training-only probability of replacing history by physical zero",
    )
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument(
        "--overfit", action="store_true", help="Train and diagnose only four training demos"
    )
    train(parser.parse_args())
