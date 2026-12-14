"""Distil native YOPO trajectories and optionally learn action-conditioned visual dynamics."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from policy.models.backbone import YopoBackbone
from policy.models.head import YopoHead
from tangent import tangent_hybrid_loss
from torch import nn

Data = dict[str, torch.Tensor]


def load_data(
    directory: Path, horizon: int, n_valid: int
) -> tuple[Data, torch.Tensor, torch.Tensor]:
    """Select transition starts before joining trajectories to avoid cross-flight windows."""
    report = json.loads((directory / "report.json").read_text())
    examples = {key: [] for key in ("depth", "obs", "end", "cost")}
    train, valid = [], []
    offset = 0
    rows = report["rows"]
    if not 0 < n_valid < len(rows) or len({r["seed"] for r in rows}) != len(rows):
        raise ValueError("need distinct maps and nonempty training/validation splits")
    if len({r["map_sha256"] for r in rows}) != len(rows):
        raise ValueError("duplicate voxel maps")
    if set(report["weights"]) != {"epoch50"}:
        raise ValueError("expected the original YOPO teacher")
    for n, row in enumerate(rows):
        with np.load(directory / f"{row['seed']}.npz") as d:
            length = row["epoch50"]["depth_frames"]
            for key, values in examples.items():
                if len(d[key]) != length:
                    raise ValueError("incomplete trajectory")
                values.append(d[key])
            split = train if n < len(rows) - n_valid else valid
            split.extend(range(offset, offset + length - horizon))
            offset += length
    if not train or not valid:
        raise ValueError("no transitions in a split, check horizon and recordings")
    data = {key: torch.from_numpy(np.concatenate(v)).cuda() for key, v in examples.items()}
    data["cost"] = data["cost"].flatten(1)
    choice = data["cost"].argmin(1)
    onehot = F.one_hot(choice, 15).float()
    action = data["end"].flatten(2).transpose(1, 2)[torch.arange(offset, device="cuda"), choice]
    data["actions"] = torch.cat((onehot, action), 1)
    return data, torch.tensor(train, device="cuda"), torch.tensor(valid, device="cuda")


class Planner(nn.Module):
    """Adapter with an exportable YOPO-Simple state dict and a latent side output."""

    def __init__(self, initial: Path):
        """Keep the stem, residual blocks and batch statistics fixed."""
        super().__init__()
        self.image_backbone = YopoBackbone(64)
        self.yopo_head = YopoHead(73, 10)
        self.load_state_dict(torch.load(initial, map_location="cpu", weights_only=True))
        self.image_backbone.requires_grad_(False)
        self.image_backbone.cnn.output_layer.requires_grad_(True)
        self.eval()

    @torch.no_grad()
    def cache(self, data: Data) -> None:
        """Precompute frozen activations and the initial normalized visual target."""
        cnn = self.image_backbone.cnn
        stem = nn.Sequential(
            cnn.conv1, cnn.bn1, cnn.relu, cnn.layer1, cnn.layer2, cnn.layer3, cnn.layer4
        )
        depth = data.pop("depth")
        data["h"] = torch.cat([stem(x.float() / 255.0) for x in depth.split(256)])
        data["anchor"] = F.normalize(cnn.output_layer(data["h"]).flatten(1), dim=1)
        test = depth[:8].float() / 255.0
        torch.testing.assert_close(cnn(test), cnn.output_layer(data["h"][:8]), rtol=3e-4, atol=3e-5)

    def forward(
        self, h: torch.Tensor, obs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project cached features and return endpoints, flattened costs and a unit latent."""
        feature = self.image_backbone.cnn.output_layer(h)
        out = self.yopo_head(torch.cat((obs, feature), dim=1))
        return (
            out[:, :9].tanh(),
            F.softplus(out[:, 9].flatten(1)),
            F.normalize(feature.flatten(1), dim=1),
        )


class Dynamics(nn.Module):
    """Predict the change in visual state over a chunk of selected primitives."""

    def __init__(self, horizon: int):
        """Combine the spatial visual code, camera state and one action per tick."""
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(960 + 9 + 24 * horizon, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, 512),
            nn.GELU(),
            nn.Linear(512, 960),
        )

    def forward(self, z: torch.Tensor, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Read the central cell for the camera-frame state."""
        return self.mlp(torch.cat((z * 30, obs[:, :, 1, 2], action.flatten(1)), 1)) / 30


def step_loss(
    planner: Planner,
    dynamics: Dynamics,
    d: Data,
    idx: torch.Tensor,
    offsets: torch.Tensor,
    mode: str,
    weight: float,
) -> torch.Tensor:
    """Combine policy distillation with optional future-state and tangent losses."""
    end, cost, z = planner(d["h"][idx], d["obs"][idx])
    teacher = d["cost"][idx]
    bc = (
        F.smooth_l1_loss(end, d["end"][idx], beta=0.10)
        + F.smooth_l1_loss(cost, teacher, beta=0.20)
        + 0.1
        * F.kl_div(
            F.log_softmax(-cost / 0.15, 1), F.softmax(-teacher / 0.15, 1), reduction="batchmean"
        )
    )
    if mode == "bc":
        return bc
    future = d["anchor"][idx + len(offsets)]
    actions = d["actions"][idx[:, None] + offsets]
    if mode == "noact":
        actions = torch.zeros_like(actions)
    m = dynamics(z, d["obs"][idx], actions)
    dynamic = (z + m - future).square().sum(1).mean()
    if mode in ("hybrid", "noact"):
        alignment = tangent_hybrid_loss(
            m, future - d["anchor"][idx], w_l1=2.0, w_norm=1.0, w_cka=0.6
        )
        dynamic = dynamic + alignment["loss"]
    return bc + weight * dynamic


@torch.no_grad()
def metrics(
    planner: Planner,
    dynamics: Dynamics | None,
    data: Data,
    val: torch.Tensor,
    offsets: torch.Tensor | None,
    mode: str,
) -> dict[str, float]:
    """Weight batch-level metrics by the number of held-out temporal windows."""
    results = []
    for idx in val.split(512):
        end, cost, z = planner(data["h"][idx], data["obs"][idx])
        target = data["cost"][idx]
        row = {
            "end_mae": (end - data["end"][idx]).abs().mean(),
            "score_mae": (cost - target).abs().mean(),
            "top1": (cost.argmin(1) == target.argmin(1)).float().mean(),
        }
        if mode != "bc":
            assert dynamics is not None and offsets is not None
            future = data["anchor"][idx + len(offsets)]
            act = data["actions"][idx[:, None] + offsets]
            if mode == "noact":
                act = torch.zeros_like(act)
            m = dynamics(z, data["obs"][idx], act)
            shuffled = dynamics(z, data["obs"][idx], act.roll(len(idx) // 2, 0))
            dz = future - data["anchor"][idx]
            hybrid = tangent_hybrid_loss(m, dz)
            row.update(
                cos=hybrid["cos"],
                cka=hybrid["cka"],
                shuffled_cos=F.cosine_similarity(shuffled, dz).mean(),
                pred_sqerr=(z + m - future).square().sum(1).mean(),
                copy_sqerr=(data["anchor"][idx] - future).square().sum(1).mean(),
            )
        results.append((len(idx), row))
    return {k: float(sum(n * r[k] for n, r in results) / len(val)) for k in results[0][1]}


@torch.no_grad()
def probe(planner: Planner, data: Data, train: torch.Tensor, val: torch.Tensor) -> dict[str, float]:
    """Refit one fixed ridge probe for relative teacher costs on each visual space."""
    visual = F.normalize(planner.image_backbone.cnn.output_layer(data["h"]).flatten(1), dim=1)
    x = torch.cat((visual, data["obs"][:, :, 1, 2]), 1)
    x = (x - x[train].mean(0)) / x[train].std(0).clamp_min(1e-6)
    y = data["cost"] - data["cost"].mean(1, keepdim=True)
    bias = y[train].mean(0)
    design = x[train]
    ridge = 0.01 * len(train) * torch.eye(x.shape[1], device=x.device)
    coef = torch.linalg.solve(design.T @ design + ridge, design.T @ (y[train] - bias))
    pred = x[val] @ coef + bias
    return dict(
        probe_mae=float((pred - y[val]).abs().mean()),
        probe_top1=float((pred.argmin(1) == data["cost"][val].argmin(1)).float().mean()),
    )


def run(
    args: argparse.Namespace,
    data: Data,
    train: torch.Tensor,
    val: torch.Tensor,
    seed: int,
    mode: str,
    weight: float,
) -> dict:
    """Start each variant from identical parameters and replay matched minibatches."""
    torch.manual_seed(seed)
    start = time.monotonic()
    planner = Planner(args.initial).cuda().to(memory_format=torch.channels_last)
    dynamics = Dynamics(args.horizon).cuda()
    opt = torch.optim.AdamW(
        [
            {"params": planner.image_backbone.cnn.output_layer.parameters(), "lr": args.lr},
            {"params": planner.yopo_head.parameters(), "lr": args.lr},
            {"params": dynamics.parameters(), "lr": 5e-4},
        ],
        weight_decay=1e-3,
        fused=True,
    )
    offsets = torch.arange(args.horizon, device="cuda")
    indices = torch.randint(len(train), (args.steps, args.batch), device="cuda")
    history = []
    for step, positions in enumerate(indices, start=1):
        opt.zero_grad(set_to_none=True)
        loss = step_loss(planner, dynamics, data, train[positions], offsets, mode, weight)
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == args.steps:
            row = {
                "step": step,
                "loss": float(loss.detach()),
                "seconds": round(time.monotonic() - start, 2),
            }
            if step == args.steps:
                row.update(metrics(planner, dynamics, data, val, offsets, mode))
                row.update(probe(planner, data, train, val))
            print(mode, seed, weight, row)
            history.append(row)
    run_id = f"{mode}-{weight:g}-{seed}"
    path = args.out / (run_id + ".pth")
    torch.save({k: v.cpu().contiguous() for k, v in planner.state_dict().items()}, path)
    return dict(
        name=run_id, checkpoint=hashlib.sha256(path.read_bytes()).hexdigest(), history=history
    )


def main() -> None:
    """Cache the teacher trajectories once and train all requested arms."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=Path, default=Path("assets/yopo/jax/policy.pth"))
    parser.add_argument("--data", type=Path, default=Path("outputs/demos"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[31])
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["bc", "jepa", "hybrid", "noact"],
        default=["bc", "jepa", "hybrid"],
    )
    parser.add_argument("--weights", nargs="+", type=float, default=[0.1])
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--valid", type=int, default=16)
    args = parser.parse_args()
    if min(args.steps, args.batch, args.horizon) < 1 or min(args.weights) < 0 or args.lr <= 0:
        parser.error("steps, batch, horizon and lr must be positive and weights nonnegative")
    args.out.mkdir(exist_ok=False, parents=True)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32 = False
    data, train, val = load_data(args.data, args.horizon, args.valid)
    initial = Planner(args.initial).cuda().to(memory_format=torch.channels_last)
    initial.cache(data)
    baseline = metrics(initial, None, data, val, None, "bc")
    baseline.update(probe(initial, data, train, val))
    result = dict(
        config=vars(args),
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(),
        train_windows=len(train),
        validation_windows=len(val),
        initial=baseline,
        runs=[],
    )
    print(result)
    for seed in args.seeds:
        for mode in args.modes:
            for weight in [0.0] if mode == "bc" else args.weights:
                result["runs"].append(run(args, data, train, val, seed, mode, weight))
                (args.out / "report.json").write_text(
                    json.dumps(result, default=str, indent=2, allow_nan=False) + "\n"
                )


if __name__ == "__main__":
    main()
