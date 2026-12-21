"""Three-step Open Solved JEPA and reset-frame waypoint consistency on short demonstrations."""

import argparse
import json
import math
import os
import time
from contextlib import contextmanager
from pathlib import Path

import torch
from torch.nn import functional as F

from scale_nav.full_dataset import digest, epoch_batches, load_dict
from scale_nav.metric_transition import MetricTransition
from scripts.export_metric import export
from scripts.train_metric import batch, evaluate, prepare
from scripts.train_student import schedule, write_json

METHODS = ("jepa", "bc", "geometry", "rollout", "base")


def static_tangent(pred_m, target_dz, sem_fiber, w_cos, w_l1, w_norm, w_cka, w_pair):
    """Same Open Solved JEPA hybrid objective without data-dependent boolean indexing."""
    from cka_losses import linear_cka

    def direction(p, t):
        mask = t.norm(dim=-1) > 1e-4
        loss = 1 - F.cosine_similarity(p, t, dim=-1, eps=1e-6)
        return (mask * loss).sum() / mask.sum().clamp_min(1)

    p, t = pred_m.float(), target_dz.float()
    cka = 1 - 0.5 * (linear_cka(p, t, eps=1e-6) + linear_cka(sem_fiber.float(), t, eps=1e-6))
    total = (
        w_cos * direction(p, t)
        + w_l1 * F.smooth_l1_loss(p, t, beta=0.05)
        + w_norm * F.smooth_l1_loss(p.norm(dim=-1), t.norm(dim=-1), beta=0.05)
        + w_cka * cka
        + w_pair * direction(p - p.roll(1, 0), t - t.roll(1, 0))
    )
    return {"loss": total}


@contextmanager
def graph_losses():
    """Keep SADL's trainable capacity loss, omit the unused no-grad eigenvalue diagnostics."""
    from collapse_study import regularizers

    from scale_nav import transition

    previous = transition.tangent_hybrid_loss
    diagnostics = regularizers._capacity_spectrum_stats
    options = {"INTACT_CAPACITY_FAST_LINALG": "1", "INTACT_SKIP_SLOGDET_CHECKS": "1"}
    saved = {k: os.getenv(k) for k in options}
    try:
        os.environ.update(options)
        transition.tangent_hybrid_loss = static_tangent
        regularizers._capacity_spectrum_stats = lambda x: (x.new_full((), float("nan")),) * 2
        yield
    finally:
        transition.tangent_hybrid_loss = previous
        regularizers._capacity_spectrum_stats = diagnostics
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k)
            else:
                os.environ[k] = v


def reset_error(pred, target, yaw):
    """Transport endpoint errors from each camera into the start frame."""
    x, y = (pred - target).unbind(-1)
    c, s = yaw.cos(), yaw.sin()
    return torch.stack((x * c - y * s, x * s + y * c), -1)


def pair_loss(error):
    """Penalize endpoint variation between first, intermediate and final observations."""
    a, b, c = error.unbind(1)
    return F.smooth_l1_loss(torch.cat((a, a, b)), torch.cat((b, c, c)), beta=0.25)


class Consistent(MetricTransition):
    """Retain existing parameters and inference. Expose the two decoder passes during training."""

    def decode(self, z, text, hints, prev):
        out = super().decode(z, text, hints, prev)
        if self.training:
            if z.size(1) == 4:
                self.window = z
            elif z.size(1) == 3:
                self.anchor_prediction = out[0]
        return out

    def objective(self, tensors, method):
        terms = self(*tensors)
        _, _, _, _, _, actions, _, _, _, _, hint, goal = tensors
        x = self.window
        err = reset_error(self.anchor_prediction, goal, hint[..., 2])
        geometry = pair_loss(err)
        # Roll the learned transition forward using only the initial observation
        # and the next three measured commands. Later images are detached targets.
        z = x[:, :1]
        u = self.action_encoder(actions)
        for k in range(3):
            z = self.forecast(z, u[:, k : k + 1])
            if k == 1:
                second = z
        rollout = F.mse_loss(torch.cat((second, z), 1), x[:, 2:].detach())
        loss = terms["supervised"] if method == "bc" else terms["loss"]
        if method in ("jepa", "bc", "geometry"):
            loss = loss + 1.2 * geometry
        if method in ("jepa", "rollout"):
            loss = loss + 0.65 * rollout
        return {**terms, "geometry": geometry, "rollout": rollout, "loss": loss}


def train(a, d, method, seed):
    dest = a.output / "upper" / method / f"wp-{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    net = Consistent(seed, dual=True, compass=True, centered=True).cuda()
    profiles = d.phrases[:, d.train_ids].reshape(-1, 768)
    net.tangent_head.e_mean.copy_(F.normalize(profiles.float(), dim=-1).mean(0))
    total = math.ceil(len(d.windows) / a.batch) * a.epochs
    config = {
        "kind": "metric_bc" if method == "bc" else "metric_jepa",
        "seed": seed,
        "dual": True,
        "compass": True,
        "centered": True,
        "siglip_text": digest(a.siglip_text),
        "short_routes": d.short,
        "features": d.sha,
        "mirror": d.mirror_sha,
        "labels": digest(d.root / "pack" / "labels.npz"),
        "steps": total,
        "epochs": a.epochs,
        "lr": a.lr,
        "batch": a.batch,
        "recipe": method,
        "graph": not a.eager,
        "trainable": sum(p.numel() for p in net.parameters()),
    }
    if (dest / "selected.json").exists():
        previous = json.loads((dest / "config.json").read_bytes())
        result = json.loads((dest / "selected.json").read_bytes())
        if previous != config or digest(dest / "best.pt") != result["sha256"]:
            raise ValueError("Different run in destination")
        return result
    write_json(dest / "config.json", config)
    rate = torch.zeros((), device="cuda")
    opt = torch.optim.AdamW(
        net.parameters(), lr=rate, capturable=True, weight_decay=0.01, fused=True
    )
    g = torch.Generator(device="cuda").manual_seed(2345 + seed)
    ids = torch.zeros(a.batch, device="cuda", dtype=torch.long)

    def update():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            terms = net.objective(batch(d, ids), method)
        terms["loss"].backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        return [*terms, "grad"], torch.stack([v.detach() for v in terms.values()] + [norm])

    graph = None
    t = time.monotonic()
    step = 0
    best = float("inf")
    with (dest / "metrics.jsonl").open("w") as log:
        for epoch in range(1, a.epochs + 1):
            net.train()
            history = []
            for order in epoch_batches(len(d.windows), a.batch, g, d.device):
                step += 1
                ids.copy_(order)
                rate.fill_(schedule(step, total, a.lr))
                if a.eager or step <= 4:
                    keys, values = update()
                else:
                    if graph is None:
                        graph = torch.cuda.CUDAGraph()
                        with graph_losses(), torch.cuda.graph(graph):
                            keys, values = update()
                    graph.replay()
                history.append(values.clone())
                if step in (1, 10, 100):
                    print(method, seed, step, float(values[0]), time.monotonic() - t, flush=True)
            stats = dict(zip(keys, torch.stack(history).mean(0).tolist(), strict=True))
            val = evaluate(net, d)
            record = {
                "epoch": epoch,
                "step": step,
                "seed": seed,
                "train": stats,
                "val": val,
                "seconds": time.monotonic() - t,
            }
            print(json.dumps(record, allow_nan=False), file=log, flush=True)
            print(
                method,
                seed,
                epoch,
                "val",
                val["selection"],
                "drift",
                val["drift_m"],
                record["seconds"],
                flush=True,
            )
            if val["selection"] < best:
                best = val["selection"]
                torch.save(
                    {
                        **config,
                        "epoch": epoch,
                        "model": net.state_dict(),
                        "mean": d.mean,
                        "std": d.std,
                        "text_fit": d.fits["siglip"],
                    },
                    dest / "best.part",
                )
                (dest / "best.part").replace(dest / "best.pt")
    ck = load_dict(dest / "best.pt")
    net.load_state_dict(ck["model"])
    val = evaluate(net, d, True)
    if abs(val["selection"] - best) > 1e-5:
        raise RuntimeError("Wrong selected weights")
    result = {"seed": seed, "epoch": ck["epoch"], "sha256": digest(dest / "best.pt"), "val": val}
    write_json(dest / "selected.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("/nav/data/full"))
    p.add_argument("--source", type=Path, default=Path("/nav/refs/ScaleNav"))
    p.add_argument(
        "--siglip-text", type=Path, default=Path("/nav/runs/dec20/poses/train-siglip.pt")
    )
    p.add_argument("--output", type=Path, default=Path("/nav/runs/refocus/consistent"))
    p.add_argument("--methods", nargs="+", choices=METHODS, default=["jepa", "bc"])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch", type=int, default=192)
    p.add_argument("--lr", type=float, default=0.00035)
    p.add_argument("--eager", action="store_true")
    a = p.parse_args()
    a.dual = a.short_routes = True
    data = prepare(a)
    print("Loaded", len(data.windows), flush=True)
    torch.cuda.synchronize()
    with torch.cuda.stream(torch.cuda.Stream()):
        for method in a.methods:
            for seed in a.seeds:
                result = train(a, data, method, seed)
                export(a.output / "upper" / method, a.output / "export" / method, result)
                torch.cuda.synchronize()


if __name__ == "__main__":
    main()
