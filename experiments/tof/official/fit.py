"""Transfer the authors' original eight-frame INTACT objective and SADL to ToF."""

import argparse
import ast
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import torch
from torch import nn

SRC = Path("outputs/official-src")
sys.path.insert(0, str(SRC / "INTACT-JEPA"))
sys.path.insert(0, str(SRC / "SADL/src/model/collapse_study"))
from jepa import JEPA
from module import MLP, ARPredictor, Embedder, IntentActionActor, SIGReg
from regularizers import CanonicalCapacityMatching


def load_losses():
    # The standalone tensor functions have no Lightning/Hydra/SWM dependencies.
    path = SRC / "INTACT-JEPA/train.py"
    tree = ast.parse(path.read_text())
    names = {"construct_intents", "predict_adjacent_latents", "paired_intent_action_loss"}
    tree.body = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name in names]
    assert {f.name for f in tree.body} == names
    namespace = dict(torch=torch)
    exec(compile(tree, str(path), "exec"), namespace)
    return NS(**namespace)


losses = load_losses()


class StateEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(344, 64), nn.ELU(), nn.Linear(64, 64), nn.ELU(), nn.Linear(64, 32), nn.ELU()
        )

    def forward(self, x, interpolate_pos_encoding=True):
        return NS(last_hidden_state=self.net(x)[:, None])


def network():
    return JEPA(
        encoder=StateEncoder(),
        predictor=ARPredictor(
            num_frames=3, depth=2, heads=2, mlp_dim=128, input_dim=32, hidden_dim=32, dim_head=16
        ),
        action_encoder=Embedder(input_dim=4, emb_dim=32),
        projector=MLP(32, 128, 32, norm_fn=nn.BatchNorm1d),
        pred_proj=MLP(32, 128, 32, norm_fn=nn.BatchNorm1d),
        intent_actor=IntentActionActor(
            embed_dim=32, action_emb_dim=32, action_dim=4, hidden_dim=96, depth=3
        ),
    )


def dataset(path, worlds, keep):
    with np.load(path) as data:
        x, u, done = [data[k][:, :worlds].copy() for k in ("x", "u", "done")]
    if not keep:
        x[:, :, :280].reshape(*x.shape[:2], 10, 28)[:, :, :, 20:24] = 0
    prev = np.zeros_like(u)
    prev[1:] = np.where(done[:-1, :, None], 0.0, u[:-1])
    valid = ~np.logical_or.reduce([done[i : len(done) - 7 + i] for i in range(7)])
    starts = np.flatnonzero(valid.ravel())
    device = lambda a: torch.as_tensor(a, device="cuda")
    return (
        device(x.reshape(-1, 344)),
        device(u.reshape(-1, 4)),
        device(prev.reshape(-1, 4)),
        device(starts),
        torch.arange(8, device="cuda") * x.shape[1],
    )


def save(path, models, meta):
    weights = {
        name + "." + k: v.detach().cpu().numpy()
        for name, m in models.items()
        for k, v in m.state_dict().items()
    }
    np.savez(path, **weights)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2, allow_nan=False))


def fit(args, seed, variant, source):
    torch.manual_seed(seed)
    model = network().cuda()
    guide = nn.Sequential(
        nn.Linear(344, 128), nn.ELU(), nn.Linear(128, 128), nn.ELU(), nn.Linear(128, 344)
    ).cuda()
    head = nn.Linear(32, 4).cuda()
    reg = CanonicalCapacityMatching(
        SIGReg(num_proj=args.proj),
        output_weight=0.015,
        bridge_weight=0.01,
        mode="reference_excitation_free_energy",
        demand_alpha=0.5,
        snr=9.0,
        ridge=1e-3,
    ).cuda()
    cfg = NS(loss=NS(intent=NS(local_weight=0.1, goal_weight=0.05)))
    modules = dict(model=model, guide=guide, head=head)
    opt = torch.optim.AdamW(
        [{"params": m.parameters()} for m in modules.values()],
        lr=0.0005,
        weight_decay=0.001,
        fused=True,
    )
    x, u, prev, starts, offsets = source
    generator = torch.Generator(device="cuda").manual_seed(seed + 20000)
    start = time.monotonic()
    trajectory = []
    metrics = []
    tags = [
        "loss",
        "guide_mse",
        "bc",
        "prediction",
        "sigreg",
        "local_nll",
        "goal_nll",
        "bridge",
        "active",
    ]
    for t in range(args.steps):
        fraction = t / args.steps
        lr = args.lr * (
            min((t + 1) / max(1, args.steps * 0.01), 1)
            if fraction < 0.01
            else 0.5 + 0.5 * np.cos(np.pi * (fraction - 0.01) / 0.99)
        )
        for group in opt.param_groups:
            group["lr"] = float(lr)
        idx = (
            starts[torch.randint(len(starts), (args.batch,), device="cuda", generator=generator)][
                :, None
            ]
            + offsets
        )
        pixels = x[idx]
        last = prev[idx]
        actions = u[idx]
        opt.zero_grad(set_to_none=True)
        h = model.encoder.net(pixels)
        z = model.projector(h.flatten(0, 1)).reshape_as(h)
        goal = guide(pixels[:, 0])
        guide_mse = (goal - pixels[:, -1]).square().mean()
        zero = h.new_zeros(())
        bc = (
            (
                head(
                    h[:, :-1] if variant == "plain" or args.aux is not None else h[:, :-1].detach()
                ).tanh()
                - actions[:, :-1]
            )
            .square()
            .mean()
        )
        prediction = sig = local = goal_nll = bridge = active = zero
        if variant == "plain":
            objective = zero
        elif variant in ("actor", "control"):
            if variant == "control":
                # Causal forecast is available to this control at training and deployment.
                predicted = guide(pixels[:, :-1]).detach()
                z_goal = model.projector(model.encoder.net(predicted).flatten(0, 1)).reshape_as(
                    z[:, :-1]
                )
                intent = z_goal - z[:, :-1]
            else:
                intent = torch.zeros_like(z[:, :-1])
            nll = model.action_nll(z[:, :-1], intent, last[:, :-1], actions[:, :-1])
            objective = 0.15 * nll["loss"]
            goal_nll = nll["loss"]
        else:
            guesses = losses.predict_adjacent_latents(model, z, model.action_encoder(actions), 3)
            prediction = (guesses - z[:, 1:]).square().mean()
            intent = losses.paired_intent_action_loss(model, z, last[:, :-1], actions[:, :-1], cfg)
            local, goal_nll = intent["local_nll"], intent["goal_nll"]
            if variant == "sadl":
                stats = reg(h, z.transpose(0, 1))
                sig, bridge, active = (
                    stats["sigreg_loss"],
                    stats["rvp_loss"],
                    stats["bridge_active"],
                )
            else:
                sig = reg.output_regularizer(z.transpose(0, 1))
            objective = prediction + intent["intent_loss"] + 0.015 * sig + bridge
        loss = (objective if args.aux is None else args.aux * objective) + guide_mse + bc
        loss.backward()
        for m in modules.values():
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        metrics.append(
            torch.stack(
                [
                    v.detach()
                    for v in (loss, guide_mse, bc, prediction, sig, local, goal_nll, bridge, active)
                ]
            )
        )
        if t == 0 or (t + 1) % 100 == 0 or t + 1 == args.steps:
            record = dict(zip(tags, torch.stack(metrics).mean(0).cpu().tolist(), strict=True))
            if not all(np.isfinite(list(record.values()))):
                raise FloatingPointError(record)
            trajectory.append(dict(step=t + 1, **record))
            print(
                seed,
                variant,
                t + 1,
                round(time.monotonic() - start, 2),
                np.round(list(record.values()), 6),
            )
            metrics = []
    meta = {
        **vars(args),
        "out": str(args.out),
        "seed": seed,
        "variant": variant,
        "n": len(starts),
        "trace": trajectory,
    }
    path = args.out / f"{args.teacher}-{seed}-{variant}.npz"
    save(path, modules, meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--teacher", choices=["ppo", "appo"], default="ppo")
    parser.add_argument("--seeds", type=int, nargs="+", default=[71])
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=("plain", "actor", "control", "intact", "sadl"),
        default=["plain", "actor", "control", "intact", "sadl"],
    )
    parser.add_argument("--worlds", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--proj", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=0.0005)
    parser.add_argument(
        "--aux",
        type=float,
        help="Preserve BC encoder gradients and deploy the plain head. Scale upstream losses by this weight.",
    )
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    print(torch.__version__, np.__version__, torch.cuda.get_device_name(), args)
    data = dataset(f"outputs/teacher/{args.teacher}-train.npz", args.worlds, args.keep)
    for seed in args.seeds:
        for variant in args.variants:
            if (args.out / f"{args.teacher}-{seed}-{variant}.npz").exists():
                raise FileExistsError(variant)
            fit(args, seed, variant, data)


if __name__ == "__main__":
    main()
