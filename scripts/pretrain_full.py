"""Pretrain JEPA on the full action-free ScaleNav Internet split, with disjoint validation."""

import argparse
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from scale_nav.full_dataset import FullData, digest, epoch_batches
from scale_nav.full_student import make_model, visual_pretrain
from scale_nav.visual_features import VARIANTS
from scripts.train_student import schedule, write_json


@torch.inference_mode()
def validate(net, data, name):
    net.eval()
    img, txt = VARIANTS[name]
    idx = data.val_ids
    first = data.starts[idx]
    last = first + data.lengths[idx] - 1
    images = data.images[img]
    z = net.projector(net.encoder(torch.cat((images[first], images[last]))))
    a, b = z.chunk(2)
    cmd = data.commands[idx]
    language = data.texts[txt][cmd] * net.language_scale
    pred = net.intent_head(torch.cat((a, language), dim=-1))
    sim = F.normalize(pred, dim=-1) @ F.normalize(b - a, dim=-1).T
    return {
        "segments": len(idx),
        "matched_cosine": sim.diag().mean().item(),
        "top1_same_instruction": cmd[sim.argmax(1)].eq(cmd).float().mean().item(),
    }


def run(args, data, name, seed):
    dest = args.output / f"{name}-{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "pretrain.pt").exists():
        print("Skipping existing", dest, flush=True)
        return
    _, language = VARIANTS[name]
    data.bind_text(language)
    net = make_model(name, seed).cuda()
    generator = torch.Generator(device="cuda").manual_seed(4242 + seed)
    params = [p for m in (net.encoder, net.projector, net.intent_head) for p in m.parameters()]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-3)
    total = args.epochs * ((len(data.train) + args.batch - 1) // args.batch)
    step = 0
    t = time.monotonic()
    config = {
        "name": name,
        "encoders": list(VARIANTS[name]),
        "seed": seed,
        "lr": args.lr,
        "epochs": args.epochs,
        "batch": args.batch,
        "steps": total,
        "weight_decay": 0.001,
        "train_segments": len(data.train),
        "train_frames": sum(r["frames"] for r in data.tr),
        "validation_segments": len(data.val),
        "feature_manifest_sha256": data.sha,
        "train_only_projection": True,
        "input_width": len(data.fits[language]["center"]),
        "text_sha256": digest(data.root / "text" / f"internet-{language}.pt"),
    }
    write_json(dest / "pretrain-config.json", config)
    print(name, seed, "train", config["train_segments"], "steps", total, flush=True)
    with (dest / "pretrain-metrics.jsonl").open("w") as f:
        for epoch in range(args.epochs):
            net.train()
            metrics = []
            for order in epoch_batches(len(data.train), args.batch, generator, data.device):
                step += 1
                optimizer.param_groups[0]["lr"] = schedule(step, total, args.lr)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    result = visual_pretrain(net, *data.web(name, order, epoch))
                result["loss"].backward()
                norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                optimizer.step()
                metrics.append(torch.stack([v.detach() for v in result.values()] + [norm.detach()]))
            mean = torch.stack(metrics).mean(0).tolist()
            row = {
                "step": step,
                "epoch": epoch + 1,
                "seconds": time.monotonic() - t,
                "validation": validate(net, data, name),
                "train": dict(zip([*result, "gradient"], mean, strict=True)),
            }
            print(
                name,
                seed,
                epoch + 1,
                step,
                "loss",
                round(mean[0], 4),
                "elapsed",
                round(row["seconds"], 2),
                flush=True,
            )
            f.write(json.dumps(row, allow_nan=False) + "\n")
            f.flush()
    assert step == total
    state = {n: getattr(net, n).state_dict() for n in ("encoder", "projector", "intent_head")}
    tmp = dest / "pretrain.part"
    torch.save({"config": config, "modules": state, "text_fit": data.fits[language]}, tmp)
    tmp.replace(dest / "pretrain.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "root", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--variants", nargs="+", choices=list(VARIANTS), required=True)
    p.add_argument("--epochs", type=int, default=14)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--follow", action="store_true")
    args = p.parse_args()
    data = FullData(args.root, args.source, "internet", args.variants, follow=args.follow)
    for seed in args.seeds:
        for name in args.variants:
            run(args, data, name, seed)
