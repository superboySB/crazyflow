"""Train a causal visual world model and multi-step proposal for cross-entropy planning."""

import argparse
import json
import math
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
import torch
from torch import nn

HORIZON = 10
ACT = (0, 1, 3)


def response(
    clean: Mapping[str, np.ndarray], jitter: Mapping[str, np.ndarray], length: int = 14
) -> np.ndarray:
    """Identify the impulse response of position to commands from paired noisy flights."""
    # Estimate acceleration first, then integrate twice to obtain the position response.
    # Raw absolute position contains a wind-dependent drift that biases a short FIR.
    p = jitter["xyz"].astype(np.float64) - clean["xyz"]
    du = (jitter["action"].astype(np.float64) - clean["action"])[..., ACT]
    acc = np.diff(p, n=2, axis=1, prepend=np.zeros_like(p[:, :2]))
    moved = np.pad(du, ((0, 0), (length - 1, 0), (0, 0)))
    delays = np.lib.stride_tricks.sliding_window_view(moved, length, axis=1)
    design = delays[:, :, :, ::-1].swapaxes(-1, -2).reshape(-1, length * 3)
    result = np.linalg.solve(
        design.T @ design + np.eye(length * 3) * 0.0001, design.T @ acc.reshape(-1, 3)
    )
    impulse = result.reshape(length, 3, 3).cumsum(0).cumsum(0)
    matrix = np.zeros((HORIZON, 3, HORIZON, 3), np.float32)
    for i in range(HORIZON):
        for j in range(i, HORIZON):
            matrix[i, :, j, :] = impulse[j - i]
    return matrix.reshape(3 * HORIZON, 3 * HORIZON)


class World(nn.Module):
    """Predict a free response plus a causal action response over 400 ms."""

    def __init__(self) -> None:
        """Initialize a recurrent encoder and two predicted sequences."""
        super().__init__()
        self.image = nn.Linear(960, 32)
        self.gru = nn.GRU(46, 64, batch_first=True)
        self.out = nn.Sequential(nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 6 * HORIZON))

    def forward(self, x: torch.Tensor, thumb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode the action proposal and state under mean future commands."""
        rgb = self.image(thumb.flatten(2).float() / 255.0).tanh()
        h = self.gru(torch.cat((x, rgb), -1))[0]
        return self.out(h).view(*h.shape[:2], 2, HORIZON, 3).unbind(-3)


def prepare(paths: list[Path], device: torch.device) -> dict[str, torch.Tensor]:
    """Keep frames in RGB8 and gather only the current minibatch."""
    grouped = {k: [] for k in ("x", "thumb", "xyz", "plan", "action")}
    for path in paths:
        with np.load(path) as data:
            for k in grouped:
                grouped[k].append(torch.as_tensor(data[k], device=device))
    return {k: torch.cat(v) for k, v in grouped.items()}


def run(
    args: argparse.Namespace,
    seed: int,
    train: dict[str, torch.Tensor],
    pilot: dict[str, torch.Tensor],
    mat: torch.Tensor,
    device: torch.device,
) -> None:
    """Fit a seed and validate the position error with true and mismatched actions."""
    torch.manual_seed(seed)
    net = World().to(device)
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.001, weight_decay=1.0e-3, fused=device.type == "cuda"
    )
    center = train["plan"][..., ACT].mean((0, 1))
    scale = train["plan"][..., ACT].std((0, 1)).clamp_min(0.02)
    pos_scale = torch.tensor([0.70, 0.12, 0.09], device=device)
    generator = torch.Generator(device=device).manual_seed(1000 + seed)
    target = torch.arange(32, device=device)[:, None] + torch.arange(HORIZON, device=device)
    valid = (target < 32).float()
    weight = torch.ones_like(valid)
    weight[:, 0] = 10.0
    target = target.clamp_max(31)

    def losses(
        data: dict[str, torch.Tensor], b: slice | torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Callable[[torch.Tensor], torch.Tensor],
        torch.Tensor,
    ]:
        proposal, free = net(data["x"][b], data["thumb"][b])
        xyz = data["xyz"][b][:, target]
        plan = (data["plan"][b][..., ACT][:, target] - center) / scale
        du = data["action"][b][..., ACT][:, target] - center

        def position(u: torch.Tensor) -> torch.Tensor:
            return free * pos_scale + (u.flatten(-2) @ mat).reshape_as(du)

        pred = position(du)
        policy = (weight * valid * (proposal - plan).square().mean(-1)).mean()
        model = (valid * ((pred - xyz) / pos_scale).square().mean(-1)).mean()
        return policy, model, pred, xyz, position, du

    for i in range(args.steps):
        warmup = min(1.0, (i + 1) / 40)
        opt.param_groups[0]["lr"] = (
            0.001 * warmup * (0.5 + 0.5 * math.cos(math.pi * i / args.steps))
        )
        b = torch.randint(8192, (128,), device=device, generator=generator)
        shape = (torch.rand(128, device=device, generator=generator) >= 0.32).long()
        noise = (torch.rand(128, device=device, generator=generator) < 0.5).long()
        b = b + (2 * shape + noise) * 8192
        policy, model, *_ = losses(train, b)
        opt.zero_grad(set_to_none=True)
        loss = policy + 2.5 * model
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if (i + 1) % 500 == 0:
            print(seed, i + 1, float(policy.detach()), float(model.detach()), flush=True)

    with torch.no_grad():
        net.eval()
        policy, model, pred, xyz, position, du = losses(pilot, slice(None))

        def metric(p: torch.Tensor) -> float:
            return float((p - xyz).norm(dim=-1).mul(valid).sum() / (len(p) * valid.sum()))

        report = dict(
            seed=seed,
            steps=args.steps,
            proposal_mse=float(policy),
            model_mse=float(model),
            position_m=metric(pred),
            wrong_action_m=metric(position(du.roll(1021, 0))),
        )
        if not report["position_m"] < report["wrong_action_m"]:
            raise ValueError("World model failed the action permutation check")
        print(report, flush=True)
        inputs = {k: v[:3].cpu().numpy() for k, v in pilot.items() if k in ("x", "thumb")}
        ref = net(pilot["x"][:3], pilot["thumb"][:3])
        params = {k: a.detach().cpu().numpy() for k, a in net.named_parameters()}
        np.savez_compressed(
            args.out / f"cem-{seed}.npz",
            **params,
            center=center.cpu().numpy(),
            scale=scale.cpu().numpy(),
            response=mat.cpu().numpy(),
            pos_scale=pos_scale.cpu().numpy(),
            check_x=inputs["x"],
            check_thumb=inputs["thumb"],
            check_plan=ref[0].cpu().numpy(),
            check_free=ref[1].cpu().numpy(),
        )
        (args.out / f"cem-{seed}.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )


def main() -> None:
    """Fit each model without access to test trajectories."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/shapes"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(61, 66)))
    parser.add_argument("--steps", type=int, default=3920)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.allow_tf32 = False
    a, b = [args.root / tag for tag in ("cem-orig", "cem-mix")]
    with np.load(a / "clean.npz") as clean, np.load(a / "jitter.npz") as jitter:
        mat = torch.tensor(response(clean, jitter), device=device)
    train = prepare([x / path for x in [a, b] for path in ["clean.npz", "jitter.npz"]], device)
    pilot = prepare(
        [x / path for x in [a, b] for path in ["pilot.npz", "jitter-pilot.npz"]], device
    )
    for seed in args.seeds:
        run(args, seed, train, pilot, mat, device)


if __name__ == "__main__":
    main()
