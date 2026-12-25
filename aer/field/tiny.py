"""Retrain Aer Tiny on 4 Hz ScaleNav motions. No map, depth or pretrained image encoder."""

from __future__ import annotations

import argparse
import json
import math
import threading
from http.server import HTTPServer
from pathlib import Path

import numpy as np
import torch
from scale_nav.data import load_episodes
from scale_nav.full_dataset import digest, epoch_batches, load_dict
from scale_nav.short_vln import resize_rgb, windows
from scripts.cache_reflected_text import reflect
from scripts.serve_student import handler
from scripts.short_routes import describe
from torch.nn import functional as F

from aer.field.cache import resize
from aer.model import Model

LIMITS = (0.18, 0.065, 0.26)
RECIPES = {"reference": (8, 0.10, 3.5e-4), "longer": (12, 0.55, 2.4e-4)}


class CameraPolicy(Model):
    """Expose previous motion only to the readout, never through a future latent state."""

    def _encode(self, rgb: torch.Tensor, proprio: torch.Tensor) -> tuple:
        z, _, telemetry, coarse = super()._encode(rgb, torch.zeros_like(proprio))
        return z, proprio.flatten(0, 1).float(), telemetry, coarse


class Data:
    """Pair four-frame windows with mirrored captions and metric control labels."""

    def __init__(self, nav: Path, root: Path) -> None:
        """Check split identities, actions, text variants and validation boundaries."""
        pack = nav / "data/full/pack"
        hashes = json.loads((pack / "checksums.json").read_text())
        for name in ("labels.npz", "manifest.json"):
            if digest(pack / name) != hashes[name]:
                raise ValueError(f"Stale {name}")
        rows = json.loads((pack / "manifest.json").read_text())["episodes"]
        eps = load_episodes(nav / "refs/ScaleNav", instructions="diverse")
        train = []
        valid = []
        self.rgb = torch.from_numpy(np.load(root / "camera.npy", mmap_mode="c")).cuda()
        if self.rgb.shape != (103501, 3, 64, 96) or self.rgb.dtype != torch.uint8:
            raise ValueError("Wrong camera cache")
        labels = np.load(pack / "labels.npz")
        prev, action, stop = [labels[k] for k in ("prev", "action", "stop")]
        ids = np.full(len(self.rgb), -1, np.int64)
        near = np.zeros_like(stop)
        for i, (row, ep) in enumerate(zip(rows, eps, strict=True)):
            if (row["key"], row["scene"], row["split"]) != (ep.episode_id, ep.scene_id, ep.split):
                raise ValueError("Unpaired data")
            a = row["start"]
            b = a + row["frames"]
            np.testing.assert_array_equal(action[a : b - 1], ep.actions)
            np.testing.assert_array_equal(prev[a + 1 : b], ep.actions)
            if (ids[a:b] != -1).any() or not stop[b - 1] or stop[a : b - 1].any() or prev[a].any():
                raise ValueError("Invalid episode boundary")
            ids[a:b] = i
            near[b - 3 : b] = True
            if row["split"] == "val":
                valid.extend(range(a, b))
            elif describe(ep)["keep"]:
                train.append(i)
        self.ids = torch.from_numpy(ids).cuda()
        self.valid = torch.tensor(valid, device="cuda")
        self.windows = torch.from_numpy(windows([rows[i] for i in train])).cuda()
        if (len(train), len(self.windows), len(valid)) != (1164, 38173, 5614):
            raise ValueError("Short split mismatch")
        text = load_dict(nav / "runs/dec20/poses/train-siglip.pt")
        vectors = torch.stack(
            [
                text[reflect(t) if flip else t]
                for flip in (False, True)
                for row, ep in zip(rows, eps, strict=True)
                for t in (row["instruction"], ep.instruction)
            ]
        )
        self.text = F.normalize(vectors.float().cuda(), dim=-1).view(2, len(rows), 2, 768)
        self.mean_inputs = self.text[:, train].reshape(-1, 768)
        limits = torch.tensor(LIMITS, device="cuda")
        self.prev = torch.tensor(prev, device="cuda") / limits
        self.targets = torch.tensor(action, device="cuda") / limits
        self.stop = torch.tensor(stop, device="cuda")
        self.near = torch.tensor(near, device="cuda").float()

    def batch(self, ix: torch.Tensor, drop: float, gen: torch.Generator) -> tuple:
        """Jointly augment images, mirrored commands and language."""
        indices = self.windows[ix]
        ep = self.ids[indices[:, 0]]
        flip, variant = torch.randint(2, (2, len(ix)), device="cuda", generator=gen)
        sign = 1 - 2 * flip.float()
        axes = torch.stack([torch.ones_like(sign), sign, sign], 1)[:, None]
        image = self.rgb[indices]
        image = torch.where(flip[:, None, None, None, None].bool(), image.flip(-1), image)
        gain = 0.86 + 0.28 * torch.rand((len(ix), 1, 3, 1, 1), device="cuda", generator=gen)
        image = (image.float() * gain).clamp(0, 255).byte()
        prior = self.prev[indices] * axes
        keep = (torch.rand((*indices.shape, 1), device="cuda", generator=gen) >= drop).float()
        return (
            image,
            F.pad(prior * keep, (10, 1)),
            self.text[flip, ep, variant],
            self.targets[indices] * axes,
            ~self.stop[indices],
            self.near[indices],
        )


@torch.inference_mode()
def validate(net: CameraPolicy, d: Data) -> dict:
    """Choose by normalized movement MAE + 0.15 times balanced STOP cross entropy."""
    net.eval()
    predicted = []
    logits = []
    for idx in d.valid.split(512):
        action, stop, _ = net(
            d.rgb[idx, None], F.pad(d.prev[idx, None], (10, 1)), d.text[0, d.ids[idx], 0]
        )
        predicted.append(action[:, 0, :3])
        logits.append(stop[:, 0])
    err = (torch.cat(predicted) - d.targets[d.valid])[~d.stop[d.valid]].abs().mean(0)
    y = d.near[d.valid]
    ce = F.binary_cross_entropy_with_logits(torch.cat(logits), y, reduction="none")
    balanced = (ce[y > 0].mean() + ce[y == 0].mean()) * 0.5
    net.train()
    return dict(
        selection=float(err.mean() + 0.15 * balanced),
        stop_balanced=float(balanced),
        mae=(err * err.new_tensor(LIMITS)).tolist(),
    )


def fit(data: Data, folder: Path, method: str, seed: int, recipe: str) -> None:
    """Use the same window, colour jitter and history masks for each pair."""
    epochs, drop, lr = RECIPES[recipe]
    folder.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    net = CameraPolicy("tiny", "delta" if method == "tinyj" else "bc").cuda()
    net.set_text_mean(data.mean_inputs)
    rate = torch.zeros((), device="cuda")
    optimizer = torch.optim.AdamW(net.parameters(), lr=rate, fused=True, capturable=True)
    rng = torch.Generator(device="cuda").manual_seed(2345 + seed)
    b = 192
    order = torch.empty(b, dtype=torch.long, device="cuda")
    weight = torch.tensor(22.0, device="cuda")
    total = math.ceil(len(data.windows) / b) * epochs
    best = math.inf
    graph = None
    step = 0
    # Sample all augmentation draws independently of the model's SIGReg RNG.
    aug = torch.Generator(device="cuda").manual_seed(1186 + seed)

    def update() -> torch.Tensor:
        optimizer.zero_grad(set_to_none=True)
        images, obs, text, target, move, near = inputs
        with torch.autocast("cuda", dtype=torch.bfloat16):
            act, stop, aux = net(images, obs, text, F.pad(target, (0, 1)))
            err = F.smooth_l1_loss(act[:, :, :3], target, beta=0.08, reduction="none")
            control = (err.mean(-1) * move).sum() / move.sum().clamp_min(1)
            end = F.binary_cross_entropy_with_logits(stop, near, pos_weight=weight)
            loss = 4 * control + 0.12 * end + 0.15 * sum(aux.values())
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        return torch.stack(
            [
                loss.detach(),
                control.detach(),
                end.detach(),
                norm.detach(),
                *[v.detach() for v in aux.values()],
            ]
        )

    def draws() -> tuple:
        return data.batch(order, drop, aug)

    with (folder / "metrics.jsonl").open("x") as trace:
        for epoch in range(1, epochs + 1):
            history = []
            for idx in epoch_batches(len(data.windows), b, rng, "cuda"):
                step += 1
                rate.fill_(
                    lr
                    * min(1, step / 80)
                    * (0.08 + 0.92 * (1 + math.cos(math.pi * step / total)) * 0.5)
                )
                order.copy_(idx)
                if step <= 6:
                    inputs = draws()
                    values = update()
                else:
                    if graph is None:
                        graph = torch.cuda.CUDAGraph()
                        graph.register_generator_state(aug)
                        with torch.cuda.graph(graph):
                            inputs = draws()
                            values = update()
                    graph.replay()
                history.append(values.clone())
            scores = validate(net, data)
            tags = ["loss", "control", "stop", "gradient"] + (
                ["forward", "inverse", "tangent", "sigreg"] if method == "tinyj" else []
            )
            train = dict(zip(tags, torch.stack(history).mean(0).tolist(), strict=True))
            trace.write(
                json.dumps(dict(epoch=epoch, step=step, train=train, val=scores), allow_nan=False)
                + "\n"
            )
            trace.flush()
            print(method, seed, recipe, epoch, scores, flush=True)
            if scores["selection"] < best:
                best = scores["selection"]
                ck = dict(
                    kind=method,
                    seed=seed,
                    recipe=recipe,
                    epoch=epoch,
                    step=step,
                    mode=net.mode,
                    weights=sum(p.numel() for p in net.parameters()),
                    val=scores,
                    model=net.state_dict(),
                )
                torch.save(ck, folder / "best.pt")
    print("Selected", method, seed, best, flush=True)


def serve(root: Path, nav: Path, port: int) -> None:
    """Only allow the benchmark instructions already encoded by the frozen text tower."""
    text = load_dict(nav / "runs/dec20/poses/eval-siglip.pt")
    vectors = {
        s: F.normalize(torch.stack([v, text[reflect(s)]]).float().cuda(), dim=1)
        for s, v in text.items()
    }
    axes = torch.tensor([[1, 1, 1], [1, -1, -1]], device="cuda")
    scale = torch.tensor(LIMITS, device="cuda")
    services = []

    def open_service(tag: str, seed: int, number: int) -> None:
        name = f"{tag}{seed}"
        path = root / f"{name}.pt"
        ck = load_dict(path)
        if (ck["kind"], ck["seed"]) != (tag, seed):
            raise ValueError("Mismatched policy")
        net = CameraPolicy("tiny", ck["mode"]).deploy()
        net.load_state_dict(ck["model"])
        net = net.cuda()
        health = dict(ok=True, kind=name, seed=seed, checkpoint_sha256=digest(path))

        # One HTTP server serializes each policy's calls. Use separate graph
        # buffers so different seeds can serve independent simulators concurrently.
        image = torch.zeros(3, 64, 96, dtype=torch.uint8, device="cuda")
        motion = torch.zeros(3, device="cuda")
        language = next(iter(vectors.values())).clone()
        graph = torch.cuda.CUDAGraph()

        def forward() -> torch.Tensor:
            x = torch.stack([image, image.flip(-1)])
            prev = axes * motion / scale
            action, logits, _ = net(x[:, None], F.pad(prev[:, None], (10, 1)), language)
            return torch.cat(
                ((action[:, 0, :3] * axes).mean(0) * scale, logits.mean().sigmoid().view(1))
            )

        torch.cuda.synchronize()
        with torch.cuda.stream(torch.cuda.Stream()), torch.inference_mode():
            for _ in range(4):
                expected = forward()
            with torch.cuda.graph(graph):
                output = forward()
            graph.replay()
            torch.testing.assert_close(output, expected)
        torch.cuda.synchronize()

        checked = 0

        @torch.inference_mode()
        def predict(rgb: np.ndarray, instruction: str, previous: np.ndarray) -> tuple:
            nonlocal checked
            image.copy_(torch.from_numpy(resize(resize_rgb(rgb)).copy()))
            motion.copy_(torch.from_numpy(previous))
            language.copy_(vectors[instruction])
            graph.replay()
            # Retain the eager module (and hence its parameter storage) in this
            # closure for the entire graph lifetime, including after startup.
            if checked < 3:
                torch.testing.assert_close(output, forward())
                checked += 1
            if not torch.isfinite(output).all():
                raise ValueError("Non-finite policy output")
            result = output.tolist()
            return result[:3], result[3]

        class Handler(handler(name, predict)):
            def do_GET(self) -> None:
                if self.path == "/health":
                    self.send_json(200, health)
                else:
                    self.send_error(404)

        server = HTTPServer(("127.0.0.1", number), Handler)
        services.append(server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        print(name, "ready", number, flush=True)

    for i, method in enumerate(("tinyj", "tinyb")):
        for seed in range(3):
            open_service(method, seed, port + i * 3 + seed)
    threading.Event().wait()


def main() -> None:
    """Run a paired training arm or start six inference endpoints."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["train", "serve"])
    p.add_argument("--root", type=Path, default=Path("/nav/runs/field"))
    p.add_argument("--nav", type=Path, default=Path("/nav"))
    p.add_argument("--method", choices=["tinyj", "tinyb"])
    p.add_argument("--recipe", choices=RECIPES, nargs="+", default=list(RECIPES))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--port", type=int, default=28630)
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    if args.task == "serve":
        serve(args.root, args.nav, args.port)
        return
    if not args.method:
        p.error("train requires --method")
    data = Data(args.nav, args.root)
    torch.cuda.synchronize()
    with torch.cuda.stream(torch.cuda.Stream()):
        for recipe in args.recipe:
            for seed in args.seeds:
                fit(
                    data,
                    args.root / "tiny" / recipe / f"{args.method}{seed}",
                    args.method,
                    seed,
                    recipe,
                )


if __name__ == "__main__":
    main()
