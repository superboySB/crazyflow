"""Matched trajectory imitation with the open_solved_jepa losses and SADL modules."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from cka_losses import OfficialSADLRegularizer, effective_rank, tangent_hybrid_loss
from module import ARPredictor, IntentActionActor
from torch import nn
from torch.nn import functional as F


class Pilot(nn.Module):
    """A causal recurrent encoder. Logged controls are excluded from both JEPA endpoints."""

    def __init__(self, pixels: bool = False, no_prev: bool = False) -> None:
        """Build the recurrent actor and the training-only prediction modules."""
        super().__init__()
        self.no_prev = no_prev
        self.image = nn.Linear(960, 32) if pixels else None
        self.gru = nn.GRU(42 if pixels else 10, 64, batch_first=True)
        self.project = nn.Linear(64, 64)
        self.intent = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 64))
        self.action = nn.Linear(4, 64)
        self.head = IntentActionActor(
            embed_dim=64, action_emb_dim=64, action_dim=4, hidden_dim=128, depth=2
        )
        self.predictor = ARPredictor(
            num_frames=8, depth=1, heads=4, mlp_dim=128, input_dim=64, hidden_dim=64, dim_head=16
        )
        self.reg = OfficialSADLRegularizer(sigreg_weight=0.08, sadl_weight=0.08)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return recurrent features and projected states for each observation."""
        inputs = x[..., :10]
        if self.image is not None:
            inputs = torch.cat((inputs, self.image(x[..., 14:]).tanh()), -1)
        h = self.gru(inputs)[0]
        return h, self.project(h)

    def embed_past(self, prev: torch.Tensor) -> torch.Tensor:
        """Embed the previous command with the selected history mask."""
        return self.action(torch.zeros_like(prev) if self.no_prev else prev)

    def direct(self, z: torch.Tensor, prev: torch.Tensor) -> torch.Tensor:
        """Predict normalized commands from the current state and predicted motion."""
        return self.head.action_mean(z, self.intent(z.detach()), self.embed_past(prev))

    def servo_loss(
        self, x: torch.Tensor, u: torch.Tensor, indices: torch.Tensor, arm: str
    ) -> dict[str, torch.Tensor]:
        """Single-intent variant of open_solved_jepa/src/bimanual_handoff.py."""
        h, z = self.encode(x)
        i = torch.arange(len(z), device=z.device)[:, None]
        c = z[i, indices]
        past = self.embed_past(x[i, indices, 10:14])
        target = u[i, indices]
        m = self.intent(c.detach())
        deploy_z = c.detach() if arm == "servo" else c
        pred = self.head.action_mean(deploy_z, m, past)
        direct = 2.5 * F.smooth_l1_loss(pred, target, beta=0.02)
        if arm == "smooth":
            return dict(total=direct, direct=direct)
        nxt = z[i, indices + 1]
        dz = nxt - c
        mu, logstd = self.head(c, dz, past)
        nll = 0.5 * ((target - mu).square() * (-2 * logstd).exp() + 2 * logstd).mean()
        local = 2.5 * F.smooth_l1_loss(mu, target, beta=0.02) + 0.2 * nll
        align = (
            F.smooth_l1_loss(m, dz.detach(), beta=0.05)
            + 1
            - F.cosine_similarity(m, dz.detach(), dim=-1).mean()
        )
        forward = F.mse_loss(self.predictor(c, self.action(target)), nxt)
        reg = self.reg(h[i, indices], c)["loss"]
        return dict(
            total=direct + local + align + forward + reg,
            direct=direct,
            local=local,
            align=align,
            forward=forward,
            reg=reg,
        )

    def losses(
        self, x: torch.Tensor, u: torch.Tensor, indices: torch.Tensor, arm: str, weight: float
    ) -> dict[str, torch.Tensor]:
        """Compute the selected objective and its component losses."""
        if arm in ("smooth", "servo"):
            return self.servo_loss(x, u, indices, arm)
        h, z = self.encode(x)
        prev = self.embed_past(x[..., 10:14])
        m = self.intent(z.detach())
        bc = F.mse_loss(self.head.action_mean(z, m, prev), u)
        if arm == "bc":
            return dict(total=bc, bc=bc)
        # Sample contiguous windows, never wrapping to a new flight.
        i = torch.arange(len(z), device=z.device)[:, None]
        c, nxt = z[i, indices], z[i, indices + 1]
        target, past = u[i, indices], prev[i, indices]
        goal = z[i, indices + 5]
        local = F.mse_loss(self.head.action_mean(c, nxt - c, past), target)
        far = F.mse_loss(self.head.action_mean(c, (goal.detach() - c) / 5, past), target)
        inverse = local + 0.6 * far
        losses = dict(bc=bc, local=local, far=far)
        aux = inverse
        if arm in ("jepa", "hybrid"):
            forward = F.mse_loss(self.predictor(c, self.action(target)), nxt)
            reg = self.reg(h[i, indices], c)["loss"]
            losses.update(forward=forward, reg=reg)
            aux = aux + forward + reg
        if arm == "hybrid":
            hybrid = tangent_hybrid_loss(
                m[i, indices].flatten(0, 1),
                (nxt - c).detach().flatten(0, 1),
                w_l1=2.0,
                w_norm=1.0,
                w_cka=0.6,
            )["loss"]
            losses["hybrid"] = hybrid
            aux = aux + hybrid
        losses["total"] = bc + weight * aux
        return losses


def data(
    path: Path, device: str | torch.device, pixels: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load trajectories, action targets and probe labels on the requested device."""
    with np.load(path) as f:
        x, u, y = (torch.from_numpy(f[k]).to(device) for k in ("x", "action", "label"))
        if pixels:
            patches = torch.from_numpy(f["thumb"]).to(device).flatten(2) / 255
            x = torch.cat((x, patches), -1)
        return x, u, y


@torch.no_grad()
def diagnostics(
    net: Pilot,
    train: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    probe: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    center: torch.Tensor,
    scale: torch.Tensor,
) -> dict[str, float]:
    """Fit a fixed-budget position readout. No labels are used by the policy."""

    def sample(
        dataset: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x, u, y = (a[:1024] for a in dataset)
        z = net.encode(x)[1]
        pred = net.direct(z, x[..., 10:14])
        mse = F.mse_loss(pred, (u - center) / scale)
        # Approach only. The aperture is behind the camera late in each episode.
        return z[:, :14].flatten(0, 1), y[:, :14].flatten(0, 1), mse

    z0, y0, _ = sample(train)
    z1, y1, mse = sample(probe)
    z = z0 - z0.mean(0)
    w = torch.linalg.solve(
        z.T @ z + torch.eye(z.shape[1], device=z.device), z.T @ (y0 - y0.mean(0))
    )
    error = (z1 - z0.mean(0)) @ w + y0.mean(0) - y1
    return dict(
        action_mse=float(mse),
        rank=effective_rank(z1),
        position_mm=float(1000 * error.square().mean().sqrt()),
    )


def run(
    args: argparse.Namespace,
    arm: str,
    seed: int,
    train: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    probe: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> None:
    """Train one seeded policy and export its parameters and diagnostics."""
    x, action, _ = train
    torch.manual_seed(seed)
    device = x.device
    net = Pilot(args.pixels, args.no_prev).to(device)
    if arm == "servo":
        net.reg = OfficialSADLRegularizer(0.06, 0.06).to(device)
    if args.no_history:
        net.action.weight.requires_grad_(False).zero_()
    opt = torch.optim.AdamW(
        net.parameters(), lr=args.lr, weight_decay=1e-3, fused=device.type == "cuda"
    )
    center = action.mean((0, 1))
    scale = action.std((0, 1)).clamp_min(0.02)
    u = (action - center) / scale
    # Independent of any random projections drawn by SIGReg.
    stream = torch.Generator(device=device).manual_seed(seed + 1000)
    samples = torch.randint(len(x), (args.steps, args.batch), generator=stream, device=device)
    starts = torch.randint(
        24 if arm in ("smooth", "servo") else 20,
        (args.steps, args.batch, 1),
        generator=stream,
        device=device,
    )
    offsets = torch.arange(8, device=device)
    history = []
    start = time.monotonic()
    name = f"{arm}-{seed}"
    for step in range(args.steps):
        warm = min(40, args.steps // 5)
        phase = max(0, step - warm) / max(1, args.steps - warm)
        lr = args.lr * min(1.0, (step + 1) / max(1, warm)) * (0.5 + 0.5 * math.cos(math.pi * phase))
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        b = samples[step]
        loss = net.losses(x[b], u[b], starts[step] + offsets, arm, args.weight)
        loss["total"].backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if step in (0, args.steps - 1) or (step + 1) % 250 == 0:
            entry = {k: float(v.detach()) for k, v in loss.items()}
            entry.update(step=step + 1, seconds=round(time.monotonic() - start, 2))
            history.append(entry)
            print(name, entry)
    net.eval()
    report = diagnostics(net, train, probe, center, scale)
    print(name, report)
    result = dict(history=history, probe=report, seed=seed, arm=arm, args=vars(args))
    (args.out / f"{name}.json").write_text(
        json.dumps(result, indent=2, default=str, allow_nan=False) + "\n"
    )
    params = {
        k: a.detach().cpu().numpy()
        for k, a in net.named_parameters()
        if not k.startswith(("reg.", "predictor."))
    }
    if args.no_prev:
        # The action encoder still conditions the training-only AR predictor.
        # Fold deployment masking into the linear map for the exported actor.
        params["action.weight"] = np.zeros_like(params["action.weight"])
    with torch.no_grad():
        net.cpu()
        obs = probe[0][:4].cpu()
        z = net.encode(obs)[1]
        cmd = net.direct(z, obs[..., 10:14]) * scale.cpu() + center.cpu()
    np.savez_compressed(
        args.out / f"{name}.npz",
        **params,
        center=center.cpu().numpy(),
        scale=scale.cpu().numpy(),
        check_x=obs.cpu().numpy(),
        check_u=cmd.cpu().numpy(),
    )


def main() -> None:
    """Train all requested combinations of seeds and loss functions."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--probe", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pixels", action="store_true")
    mask = p.add_mutually_exclusive_group()
    mask.add_argument(
        "--no-history",
        action="store_true",
        help="Block all actions, including current action in the predictor",
    )
    mask.add_argument(
        "--no-prev",
        action="store_true",
        help="Hide previous command, retain action conditioning for prediction",
    )
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--seeds", nargs="+", type=int, required=True)
    p.add_argument(
        "--arms",
        nargs="+",
        choices=["bc", "inverse", "jepa", "hybrid", "servo", "smooth"],
        required=True,
    )
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--weight", type=float, default=0.1)
    p.add_argument("--batch", type=int, default=128)
    args = p.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device, torch.__version__, args)
    args.out.mkdir(parents=True, exist_ok=True)
    train, probe = data(args.train, device, args.pixels), data(args.probe, device, args.pixels)
    for seed in args.seeds:
        for arm in args.arms:
            run(args, arm, seed, train, probe)


if __name__ == "__main__":
    main()
