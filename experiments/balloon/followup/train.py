"""Paired, offline distillation with optional original zju3dv/SADL modules."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from collapse_study import CanonicalCapacityMatching
from intent import build_intent
from module import MLP, ARPredictor, Embedder, SIGReg
from torch import nn

SOURCE = Path("/sadl/src/model")
FILES = {
    "module.py": "aaae604d9d66159543c1c141dc3e3f95e9dabfb3d81ec3245aa734d66752b436",
    "collapse_study/regularizers.py": (
        "bd39bc1dc872d71d1698fadffc6fa1409357d6f8e5deec20970ef71f21700a7e"
    ),
}


def data(directory: Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Only sample within an episode, ending strictly before its first event."""
    manifest = json.loads((directory / "manifest.json").read_text())
    teacher = Path("examples/balloon/policy.npz")
    assert manifest["teacher_sha256"] == hashlib.sha256(teacher.read_bytes()).hexdigest()
    shards = []
    for i, info in zip(range(8410, 8418), manifest["shards"], strict=True):
        with np.load(directory / f"{i}.npz") as datafile:
            fields = tuple(datafile[k] for k in ("observations", "actions", "lengths"))
        digest = hashlib.sha256(b"".join(v.tobytes() for v in fields)).hexdigest()
        if info["seed"] != i or info["sha256"] != digest:
            raise ValueError(f"Demonstration checksum mismatch: {i}")
        shards.append(fields)
    obs, act, lengths = [
        torch.from_numpy(np.concatenate(items)) for items in zip(*shards, strict=True)
    ]
    valid = torch.arange(150)[None] + 10 < lengths[:, None]
    return obs, act, valid.nonzero()


def export(
    path: Path, model: nn.Sequential, seed: int, arm: str, steps: int, weight: float
) -> None:
    """Keep the student standalone, and label its actual training procedure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with np.load("examples/balloon/policy.npz") as source:
        config = json.loads(str(source["metadata"]))["config"]
    metadata = {
        "algorithm": "offline_behavior_cloning",
        "auxiliary": arm,
        "seed": seed,
        "config": config,
        "steps": steps,
        "auxiliary_weight": 0.0 if arm == "bc" else weight,
    }
    out = {}
    for i in range(3):
        layer = model[2 * i]
        out[f"{i}_w"] = layer.weight.detach().numpy().T
        out[f"{i}_b"] = layer.bias.detach().numpy()
    np.savez_compressed(path, metadata=np.array(json.dumps(metadata)), **out)


def fit(
    args: argparse.Namespace, seed: int, arm: str, samples: tuple, indices: torch.Tensor
) -> tuple:
    """Train one arm. The deployable network and optimizer are identical across arms."""
    torch.manual_seed(seed)
    obs, acts, windows = samples
    actor = nn.Sequential(
        nn.Linear(65, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 4), nn.Tanh()
    )
    aux = nn.ModuleDict(
        {
            "project": MLP(64, 128, 64, norm_fn=nn.BatchNorm1d),
            "action": Embedder(input_dim=20, emb_dim=64),
            "predict": ARPredictor(
                num_frames=2,
                depth=2,
                heads=4,
                dim_head=16,
                mlp_dim=128,
                input_dim=64,
                hidden_dim=64,
            ),
            "decode": MLP(64, 128, 64, norm_fn=nn.BatchNorm1d),
        }
    )
    reg = CanonicalCapacityMatching(
        SIGReg(knots=17, num_proj=1024),
        output_weight=0.015,
        bridge_weight=0.01 if arm in {"sadl", "intact_sadl"} else 0.0,
        ridge=1e-3,
        snr=9.0,
        mode="reference_excitation_free_energy",
        demand_alpha=0.5,
    )
    intent = build_intent(aux) if arm.startswith("intact") else None
    opt = torch.optim.AdamW([*actor.parameters(), *aux.parameters()], lr=1e-3, weight_decay=1e-3)
    t0 = time.monotonic()
    bc_scale = acts[windows[:, 0], windows[:, 1]].std(0).clamp_min(0.05)
    first = None
    log = args.output / f"{seed}-{arm}.jsonl"
    with log.open("x") as f:
        for step, batch in enumerate(indices, 1):
            e, t = windows[batch].T
            selection = t[:, None] + torch.tensor([0, 5, 10])
            x = obs[e[:, None], selection]
            actions = acts[e[:, None], selection]
            h = actor[:4](x)
            pred = actor[4:](h)
            bc = ((pred - actions) / bc_scale).square().mean()
            if first is None:
                first = (
                    float(bc.detach()),
                    hashlib.sha256(pred.detach().numpy().tobytes()).hexdigest(),
                )
            total = bc
            metrics = {}
            if arm != "bc":
                u = acts[e[:, None], t[:, None] + torch.arange(10)].reshape(-1, 2, 20)
                z = aux["project"](h.flatten(0, 1)).reshape(-1, 3, 64)
                raw = aux["predict"](z[:, :2], aux["action"](u))
                zhat = aux["decode"](raw.flatten(0, 1)).reshape(-1, 2, 64)
                latent = (zhat - z[:, 1:]).square().mean()
                torch.manual_seed(seed + 1000000 + step)
                terms = reg(h, z.transpose(0, 1))
                total = bc + args.weight * (latent + terms["loss"])
                metrics = {
                    "pred": latent,
                    **{
                        k: terms[k]
                        for k in (
                            "sigreg_loss",
                            "rvp_loss",
                            "capacity_gap",
                            "input_capacity",
                            "bridge_active",
                        )
                    },
                }
                if intent is not None:
                    losses = intent(z, x, u)
                    total = total + args.weight * losses["intent_loss"]
                    metrics.update(losses)
            opt.zero_grad(set_to_none=True)
            total.backward()
            # Neither branch clips the shared gradient. Auxiliary parameters have
            # their own per-parameter Adam moments and never enter a clipping norm.
            opt.param_groups[0]["lr"] = (
                0.001 * 0.5 * (1 + math.cos(math.pi * (step - 1) / args.steps))
            )
            opt.step()
            if not torch.isfinite(total):
                raise FloatingPointError((seed, arm, step))
            if step == 1 or step % 100 == 0 or step == args.steps:
                row = {
                    "step": step,
                    "bc": float(bc.detach()),
                    "total": float(total.detach()),
                    "seconds": round(time.monotonic() - t0, 2),
                    **{k: float(v.detach()) for k, v in metrics.items()},
                }
                print(json.dumps(row), file=f, flush=True)
                print(seed, arm, row, flush=True)
    export(
        args.output / "policies" / f"{seed}-{arm}.npz", actor, seed, arm, args.steps, args.weight
    )
    return first


def main() -> None:
    """Use common random minibatches for all objectives at each seed."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seeds", nargs="+", type=int, required=True)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--weight", type=float, default=0.1)
    p.add_argument(
        "--arms",
        choices=["bc", "wm", "sadl", "intact", "intact_sadl"],
        nargs="+",
        default=["bc", "wm", "sadl"],
    )
    args = p.parse_args()
    for file, digest in FILES.items():
        if hashlib.sha256((SOURCE / file).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected SADL source: {file}")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.output.mkdir(exist_ok=True, parents=True)
    samples = data(args.data)
    print("eligible windows", len(samples[-1]), flush=True)
    for seed in args.seeds:
        generator = torch.Generator().manual_seed(seed + 50000)
        indices = torch.randint(len(samples[-1]), (args.steps, args.batch), generator=generator)
        first = [fit(args, seed, arm, samples, indices) for arm in args.arms]
        assert len(set(first)) == 1
        receipt = {
            "seed": seed,
            "first_bc": first[0][0],
            "first_actions_sha256": first[0][1],
            "windows": len(samples[-1]),
            "batch_indices_sha256": hashlib.sha256(indices.numpy().tobytes()).hexdigest(),
        }
        (args.output / f"{seed}-paired.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
