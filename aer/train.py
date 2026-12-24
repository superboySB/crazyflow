"""Supervise direct controls with Open Solved JEPA transitions on rendered Crazyflow flights."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from aer.language import prompts
from aer.model import Model
from aer.render import render
from aer.task import sensors

type Corpus = tuple[torch.Tensor, ...]


def stack_rooms(scenes: list[np.ndarray]) -> np.ndarray:
    """Pad single-cabinet rooms with a disabled second cabinet for joint training."""
    size = max(x.shape[1] for x in scenes)
    return np.concatenate(
        [np.pad(x, ((0, 0), (0, size - x.shape[1]))) if x.shape[1] != size else x for x in scenes]
    )


def stop_labels(
    scene: np.ndarray, command: np.ndarray, state: np.ndarray, fraction: float
) -> np.ndarray:
    """Use an inner hover region as a conservative training label only."""
    if not 0 < fraction <= 1:
        raise ValueError("Stop margin must be in (0,1]")
    left = (command % 2 == 0) == (scene[:, 7] == 1)
    target_y = np.where(left, scene[:, 3], scene[:, 4])
    horizontal = np.hypot(
        state[..., 0] - (scene[:, 0, None] - 0.65), state[..., 1] - target_y[:, None]
    )
    vertical = np.abs(state[..., 2] - 1.25)
    speed = np.linalg.norm(state[..., 3:6], axis=-1)
    return (horizontal < 0.45 * fraction) & (vertical < 0.28 * fraction) & (speed < 0.35 * fraction)


def corpus(paths: list[Path], device: str, stop_margin: float = 1.0) -> Corpus:
    """Stage the room parameters and trajectories on the training device."""
    data = []
    for path in paths:
        with np.load(path) as r:
            state = r["trajectory"]
            if stop_margin != 1.0:
                state[..., 20] = stop_labels(r["scene"], r["instruction"], state, stop_margin)
            obs = sensors(state[..., :12], state[..., 12:16])
            data.append((r["scene"], r["instruction"], np.concatenate([state, obs], axis=-1)))
    return tuple(
        torch.from_numpy(stack_rooms(list(cols)) if j == 0 else np.concatenate(cols)).to(device)
        for j, cols in enumerate(zip(*data, strict=True))
    )


def batch(
    data: Corpus, vectors: torch.Tensor, rows: torch.Tensor, ticks: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    """Render short windows and return both issued controls and teacher targets."""
    scene, instruction, traj = data
    x = traj[rows[:, None], ticks]
    world = scene[rows].repeat_interleave(ticks.size(1), dim=0)
    rgb = render(world, x[..., :12].reshape(-1, 12)).view(*ticks.shape, 3, 64, 96)
    obs = x[..., 21:]
    # The real (noisy) action executed at t is in the proprioception recorded at t+1.
    issued = torch.cat((x[:, 1:, 12:16], torch.zeros_like(x[:, :1, 12:16])), 1)
    return rgb, obs, vectors[instruction[rows]], issued, x[..., 16:20], x[..., 20]


def dump(path: Path, obj: dict) -> None:
    """Publish a complete checkpoint atomically."""
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def train(a: argparse.Namespace) -> None:
    """Train on fixed minibatch windows and select a checkpoint by validation error."""
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    if (out / "config.json").exists():
        raise FileExistsError(f"Use a new output directory: {out}")
    if a.batch < 3 or a.frames < 2:
        raise ValueError("Use a batch of at least 3 and windows of at least 2 frames")
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = "cuda"
    raw = torch.load(a.text, map_location="cpu", weights_only=True)
    if raw["commands"] != prompts():
        raise ValueError("Text mismatch")
    vectors = raw["vectors"].to(device)
    sources = [a.data] + ([a.extra_data] if a.extra_data is not None else [])
    training = [*sources, *a.recovery]
    files = []
    for src in training:
        paths = sorted(src.glob("train-*.npz"))
        if not paths:
            raise FileNotFoundError(f"No training flights at {src}")
        files.extend(paths)
    train_data = corpus(files, device, a.stop_margin)
    valid = corpus([src / "validation.npz" for src in sources], device)
    net = Model(a.variant, a.mode).to(device)
    if a.init:
        base = torch.load(a.init, map_location="cpu", weights_only=True)
        if (base["config"]["mode"], base["config"]["variant"]) != (a.mode, a.variant):
            raise ValueError("Finetuning needs a training checkpoint of the same architecture")
        net.load_state_dict(base["model"])
    net.set_text_mean(vectors[:12])
    total = sum(p.numel() for p in net.parameters())
    config = {**vars(a), "parameters": total, "trajectories": len(train_data[0])}
    config["recovery"] = [str(d) for d in a.recovery]
    config = {k: str(v) if isinstance(v, Path) else v for k, v in config.items()}
    print(config, flush=True)
    (out / "config.json").write_text(json.dumps(config, indent=2))
    lr = torch.tensor(a.lr * 0.01, device=device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01, fused=True, capturable=True)
    b, t = a.batch, a.frames
    offsets = torch.arange(t, device=device)[None, :]
    length = train_data[2].size(1)
    # Matched, replayable minibatch windows for all methods, including BC.
    gen = torch.Generator(device=device).manual_seed(331 + a.seed)
    rows = torch.randint(len(train_data[0]), (a.steps, b), device=device, generator=gen)
    start = torch.randint(length - t + 1, (a.steps, b), device=device, generator=gen)
    start[:, : b // 10] = torch.randint(8, (a.steps, b // 10), device=device, generator=gen)
    start[:, b - b // 5 :] = torch.randint(
        16, length - 46, (a.steps, b // 5), device=device, generator=gen
    )
    row = torch.empty_like(rows[0])
    first = torch.empty_like(start[0])
    val_row = torch.randint(len(valid[0]), (8, b), device=device, generator=gen)
    val_tick = torch.randint(length - t + 1, (8, b, 1), device=device, generator=gen) + offsets

    if a.mode == "fork":
        pieces = []
        for source in sources:
            with np.load(source / "forks-train.npz") as raw_fork:
                pieces.append(dict(raw_fork))
        sample = {
            key: np.concatenate([d[key] for d in pieces])
            for key in ("state", "future", "previous", "action")
        }
        sc = torch.as_tensor(stack_rooms([d["scene"] for d in pieces]), device=device)
        poses = np.concatenate((sample["state"][:, None], sample["future"]), axis=1)
        prev = np.concatenate((sample["previous"][:, None], sample["action"]), axis=1)
        extra = torch.as_tensor(sensors(poses, prev), device=device)
        poses = torch.as_tensor(poses, device=device)
        commands = torch.as_tensor(sample["action"], device=device)
        size = b // 3
        hide_count = int(size * a.visual_forks)
        if not 0 <= a.visual_forks <= 1:
            raise ValueError("Visual fraction must be in [0,1]")
        selection = torch.randint(len(sc), (a.steps, size), device=device, generator=gen)
        branch = torch.empty_like(selection[0])
        del pieces, sample, prev

    if a.augment:
        from aer.stress import augment

    def step() -> torch.Tensor:
        opt.zero_grad(set_to_none=True)
        rgb, obs, text, issued, ref, done = batch(
            train_data, vectors, row, first[:, None] + offsets
        )
        if a.augment:
            rgb, obs = augment(rgb, obs, a.augment)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ctrl, stop, aux = net(rgb, obs, text, issued)
            if a.mode == "fork":
                rooms = sc[branch].repeat_interleave(3, 0)
                images = render(rooms, poses[branch].reshape(-1, 12)).view(size, 3, 3, 64, 96)
                fork_obs = extra[branch]
                if a.augment:
                    images, fork_obs = augment(images, fork_obs, a.augment)
                if hide_count:
                    # Remove proprioception at BOTH futures and their common start.
                    # Keep action conditioning and the entire flight-control batch intact.
                    fork_obs[:hide_count] = 0
                aux["forward"] = a.fork_weight * net.fork_loss(images, fork_obs, commands[branch])
            bc = F.smooth_l1_loss(ctrl, ref, beta=0.09)
            bce = F.binary_cross_entropy_with_logits(stop, done)
            loss = 4 * bc + 0.1 * bce + a.aux * sum(aux.values())
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        return torch.stack(
            [
                loss.detach(),
                bc.detach(),
                bce.detach(),
                norm.detach(),
                *[x.detach() for x in aux.values()],
            ]
        )

    @torch.no_grad()
    def check() -> list[float]:
        net.eval()
        vals = []
        for vi in range(len(val_row)):
            rgb, obs, text, _, ref, done = batch(valid, vectors, val_row[vi], val_tick[vi])
            ctrl, stop, _ = net(rgb, obs, text)
            vals.append(
                torch.cat(
                    [
                        (ctrl - ref).abs().mean((0, 1)),
                        F.binary_cross_entropy_with_logits(stop, done).reshape(1),
                    ]
                )
            )
        net.train()
        return torch.stack(vals).mean(0).tolist()

    best = float("inf")
    before = time.monotonic()
    graph = None
    for i in range(a.steps):
        warm = min(1.0, (i + 1) / min(a.steps // 4 + 1, 180))
        lr.fill_(a.lr * warm * (0.08 + 0.92 * (1 + math.cos(math.pi * i / a.steps)) / 2))
        row.copy_(rows[i])
        first.copy_(start[i])
        if a.mode == "fork":
            branch.copy_(selection[i])
        if i == 8 and not a.eager:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                metrics = step()
        if graph is None:
            metrics = step()
        else:
            graph.replay()
        if (i + 1) % a.every == 0 or i + 1 in (1, 50, a.steps):
            numbers = metrics.tolist()
            error = check()
            score = sum(error[:4]) + 0.15 * error[4]
            if not np.isfinite([*error, *numbers]).all():
                raise RuntimeError("Nonfinite loss")
            report = dict(
                step=i + 1,
                seconds=round(time.monotonic() - before, 2),
                loss=numbers,
                validation=error,
                score=score,
            )
            with (out / "metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(report) + "\n")
            print(
                i + 1,
                "elapsed",
                report["seconds"],
                "loss",
                np.round(numbers, 5),
                "validation",
                np.round(error, 5),
                flush=True,
            )
            if score < best or i + 1 == a.steps:
                record = dict(config=config, step=i + 1, score=score, model=net.state_dict())
                if score < best:
                    best = score
                    dump(out / "best.pt", record)
                if i + 1 == a.steps:
                    dump(out / "final.pt", record)
    print("complete", best, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("/nav/runs/data"))
    p.add_argument(
        "--extra-data",
        type=Path,
        help="Join another flight corpus, including validation and action forks",
    )
    p.add_argument(
        "--stop-margin",
        type=float,
        default=1.0,
        help="Shrink only the supervised stop region, never evaluation thresholds",
    )
    p.add_argument(
        "--recovery",
        type=Path,
        action="append",
        default=[],
        help="Additional training-only rollout directory (can repeat)",
    )
    p.add_argument("--text", type=Path, default=Path("/nav/runs/prompts.pt"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=("jepa", "bc", "delta", "fork", "fork_bc"), default="jepa")
    p.add_argument("--variant", choices=("small", "tiny", "base", "micro"), default="small")
    p.add_argument(
        "--init", type=Path, help="Warm start from matching full weights, reset optimizer"
    )
    p.add_argument(
        "--augment",
        type=float,
        default=0,
        help="Apply camera and onboard sensor perturbations in training",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--every", type=int, default=500)
    p.add_argument("--frames", type=int, default=3)
    p.add_argument("--batch", type=int, default=192)
    p.add_argument("--lr", type=float, default=0.00035)
    p.add_argument("--aux", type=float, default=1.0)
    p.add_argument(
        "--fork-weight",
        type=float,
        default=0.16,
        help="Use zero to ablate the fork loss while preserving all other losses and compute",
    )
    p.add_argument(
        "--visual-forks",
        type=float,
        default=0.0,
        help="Fraction of training forks with RGB-only latent endpoints",
    )
    p.add_argument("--eager", action="store_true")
    args = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        train(args)
