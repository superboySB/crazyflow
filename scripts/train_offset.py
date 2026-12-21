"""Fine-tune short-route waypoints on perturbed cameras and true flight transitions."""

import argparse
import hashlib
import json
import math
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
from scripts.export_metric import export
from scripts.render_recovery import COUNT, sampling
from scripts.train_metric import batch, evaluate, prepare
from scripts.train_student import schedule, write_json

# (parent family, extra offset supervision, paired view consistency)
RECIPES = {
    "jepa": ("jepa", True, True),
    "bc": ("bc", True, True),
    "views": ("jepa", True, False),
    "repeat": ("jepa", False, False),
    "repeat-bc": ("bc", False, False),
    "far": ("jepa", True, True),
    "far-bc": ("bc", True, True),
}


def load_views(d, root):
    episodes = load_episodes(d.source)
    samples = [sampling(e, i) for i, e in enumerate(episodes)]
    draws, offsets = zip(*samples, strict=True)
    d.frame = torch.tensor(np.stack(draws), device=d.device) + d.starts[:, None]
    d.offset = torch.tensor(np.stack(offsets), device=d.device, dtype=torch.float32)
    d.views = torch.empty(2, len(episodes), COUNT, 17, 1536, device=d.device, dtype=torch.float16)
    d.loc = torch.empty(len(episodes), COUNT, 3, device=d.device)
    scenes = sorted({e.scene_id for e in episodes})

    def fetch(scene):
        path = root / (scene + ".pt")
        return scene, load_dict(path), digest(path)

    fp = hashlib.sha256()
    first = 0
    with ThreadPoolExecutor(8) as pool:
        for i in range(0, len(scenes), 32):
            for scene, entry, sha in pool.map(fetch, scenes[i : i + 32]):
                end = first + len(entry["ids"])
                if entry["ids"] != list(range(first, end)) or any(
                    e.scene_id != scene for e in episodes[first:end]
                ):
                    raise ValueError(f"Cache order mismatch for {scene}")
                d.views[:, first:end].copy_(entry["features"])
                d.loc[first:end].copy_(entry["labels"])
                fp.update(sha.encode())
                first = end
            if i % 128 == 0:
                print("Views", first, flush=True)
    expected = advance(d.goal[d.frame], d.offset)
    yaw = d.loc[..., 2] - d.yaw[d.frame] - d.offset[..., 2]
    if (
        first != len(episodes)
        or not torch.isfinite(d.loc).all()
        or (expected - d.loc[..., :2]).abs().max() > 1e-4
        or (yaw.cos() - 1).abs().max() > 1e-4
    ):
        raise ValueError("Offset labels disagree with camera transforms")
    return fp.hexdigest()


def pair(d, ep, k, flip, variant):
    idx = d.frame[ep, k]
    sign = 1.0 - 2.0 * flip
    axes = torch.stack([torch.ones_like(sign), sign, sign], -1)
    text = d.phrases[flip, ep, variant]
    source = d.x[idx + len(d.ids) * flip]
    perturbed = d.views[flip, ep, k]
    shift = d.offset[ep, k] * axes
    label = d.loc[ep, k] * axes
    hint = torch.zeros((len(ep), 2, 3), device=d.device)
    hint[:, 0, 2] = d.yaw[idx] * sign
    hint[:, 1, 2] = label[:, 2]
    return torch.stack([source, perturbed], 1), text, hint, shift, label[:, :2]


def offset_weights(distance):
    """Share the same batch-wide loss scale while emphasizing recovery at a distance."""
    w = torch.where(distance >= 1.5, 8.0, 1.0)
    return w / w.mean()


def view_losses(net, d, n, *, far=False):
    ep = d.train_ids[torch.randint(len(d.train_ids), (n,), device=d.device)]
    f, c = torch.randint(2, (2, n), device=d.device)
    k = torch.randint(4, COUNT, (n,), device=d.device)
    x, text, hints, shift, goal = pair(d, ep, k, f, c)
    z = net.encode(x.flatten(0, 1)).view(n, 2, -1)
    xy, logits, *_ = net.decode(z, text, hints, torch.zeros_like(hints))
    # Camera perturbations are coordinate changes, never fake demonstration commands.
    with torch.autocast(device_type=z.device.type, enabled=False):
        distance = goal.norm(dim=-1)
        if far:
            w = offset_weights(distance)
            point = F.smooth_l1_loss(
                xy[:, 1] / net.scale, goal / net.scale, beta=0.3, reduction="none"
            ).mean(-1)
            arrival = F.binary_cross_entropy_with_logits(
                logits[:, 1], (distance <= NEAR).float(), reduction="none"
            )
            consistency = F.smooth_l1_loss(
                advance(xy[:, 0], shift), xy[:, 1], beta=0.13, reduction="none"
            ).mean(-1)
            return (w * (4 * point + arrival)).mean(), (w * consistency).mean()
        point = F.smooth_l1_loss(xy[:, 1] / net.scale, goal / net.scale, beta=0.3)
        arrival = F.binary_cross_entropy_with_logits(
            logits[:, 1], (goal.norm(dim=-1) <= NEAR).float()
        )
        consistency = F.smooth_l1_loss(advance(xy[:, 0], shift), xy[:, 1], beta=0.13)
    return 4 * point + arrival, consistency


@torch.inference_mode()
def validate(net, d, diagnose=False):
    val = evaluate(net, d, diagnose)
    ep = d.val_ids.repeat_interleave(COUNT - 4)
    k = torch.arange(4, COUNT, device=d.device).repeat(len(d.val_ids))
    errors = []
    for j in torch.arange(len(k), device=d.device).split(256):
        x, text, h, shift, goal = pair(d, ep[j], k[j], torch.zeros_like(j), torch.ones_like(j))
        z = net.encode(x.flatten(0, 1)).view(len(j), 2, -1)
        xy, *_ = net.decode(z, text, h, torch.zeros_like(h))
        errors.append(
            torch.stack(
                [
                    (xy[:, 1] - goal).norm(dim=-1),
                    (advance(xy[:, 0], shift) - xy[:, 1]).norm(dim=-1),
                ],
                1,
            )
        )
    # Diagnostics only. Selection remains the unchanged original 140-episode metric.
    val["off_path_m"], val["offset_drift_m"] = torch.cat(errors).mean(0).tolist()
    return val


def train(a, d, name, seed, fp):
    family, use_views, align = RECIPES[name]
    key = f"wp-{seed}"
    parent = a.parent / family / key
    ck = load_dict(parent / "best.pt")
    sha = digest(parent / "best.pt")
    if (
        sha != json.loads((parent / "selected.json").read_bytes())["sha256"]
        or ck["seed"] != seed
        or ck["kind"] != "metric_" + family
        or ck["short_routes"] != d.short
        or ck["features"] != d.sha
        or ck["mirror"] != d.mirror_sha
    ):
        raise ValueError("Incompatible short-route parent")
    net = MetricTransition(seed, dual=True, compass=True, centered=True).cuda()
    net.load_state_dict(ck["model"])
    cfg = {k: v for k, v in ck.items() if k not in {"model", "epoch", "text_fit", "mean", "std"}}
    cfg.update(
        parent=sha,
        views=fp,
        adaptation=name,
        epochs=a.epochs,
        steps=math.ceil(len(d.windows) / a.batch) * a.epochs,
        batch=a.batch,
        lr=a.lr,
    )
    if name in ("far", "far-bc"):
        cfg.update(far_m=1.5, far_ratio=8.0)
    out = a.root / "upper" / name / key
    out.mkdir(exist_ok=True, parents=True)
    if (out / "selected.json").exists():
        served = a.root / "export" / name / key
        selected = json.loads((out / "selected.json").read_bytes())
        deployed = json.loads((served / "selected.json").read_bytes())
        if (
            cfg != json.loads((out / "config.json").read_bytes())
            or digest(out / "best.pt") != selected["sha256"]
            or selected["sha256"] != deployed["training_sha256"]
            or digest(served / "best.pt") != deployed["sha256"]
        ):
            raise ValueError("Existing run has different configuration")
        return
    write_json(out / "config.json", cfg)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01, fused=True)
    gen = torch.Generator(device=d.device).manual_seed(6247 + seed)
    torch.manual_seed(7793 + seed)
    best = float("inf")
    step = 0
    begin = time.monotonic()
    with (out / "metrics.jsonl").open("w") as log:
        for epoch in range(a.epochs + 1):
            history = []
            if epoch:
                net.train()
                for order in epoch_batches(len(d.windows), a.batch, gen, d.device):
                    step += 1
                    opt.param_groups[0]["lr"] = schedule(step, cfg["steps"], cfg["lr"])
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        terms = net(*batch(d, order))
                        primary = terms["supervised"] if family == "bc" else terms["loss"]
                        view, geo = view_losses(net, d, len(order), far="far_ratio" in cfg)
                        loss = (
                            primary
                            + (0.85 if use_views else 0.0) * view
                            + (1.5 if align else 0.0) * geo
                        )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                    opt.step()
                    history.append(torch.stack([v.detach() for v in [loss, primary, view, geo]]))
            val = validate(net, d)
            record = {
                "epoch": epoch,
                "seed": seed,
                "step": step,
                "val": val,
                "seconds": time.monotonic() - begin,
                "losses": torch.stack(history).mean(0).tolist() if history else [],
            }
            print(json.dumps(record, allow_nan=False), file=log, flush=True)
            print(
                name,
                seed,
                epoch,
                val["selection"],
                val["off_path_m"],
                val["offset_drift_m"],
                record["seconds"],
                flush=True,
            )
            if epoch and val["selection"] < best:
                best = val["selection"]
                torch.save(
                    {**ck, **cfg, "model": net.state_dict(), "epoch": epoch}, out / "best.part"
                )
                (out / "best.part").replace(out / "best.pt")
    saved = load_dict(out / "best.pt")
    net.load_state_dict(saved["model"])
    val = validate(net, d, True)
    if abs(val["selection"] - best) > 1e-5:
        raise ValueError("Reload mismatch")
    choice = {"seed": seed, "epoch": saved["epoch"], "sha256": digest(out / "best.pt"), "val": val}
    export(out.parent, a.root / "export" / name, choice)
    write_json(out / "selected.json", choice)
    print("Selected", name, seed, choice["epoch"], val, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nav", type=Path, default=Path("/nav"))
    p.add_argument("--parent", type=Path, default=Path("/nav/runs/dec21/short/upper"))
    p.add_argument("--root", type=Path, default=Path("/nav/runs/refocus/recovery"))
    p.add_argument("--families", nargs="+", choices=RECIPES, default=list(RECIPES))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch", type=int, default=192)
    p.add_argument("--lr", type=float, default=0.00012)
    a = p.parse_args()
    poses = a.nav / "runs/dec20/poses"
    d = prepare(
        SimpleNamespace(
            root=a.nav / "data/full",
            source=a.nav / "refs/ScaleNav",
            dual=True,
            short_routes=True,
            siglip_text=poses / "train-siglip.pt",
        )
    )
    fp = load_views(d, poses / "features")
    for family in a.families:
        for seed in a.seeds:
            train(a, d, family, seed, fp)


if __name__ == "__main__":
    main()
