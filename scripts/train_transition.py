"""Train an action-conditioned transition model with a single-frame waypoint readout."""

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from scale_nav.data import load_episodes
from scale_nav.full_dataset import FullData, load_dict
from scale_nav.full_student import transform_text
from scale_nav.image_goal import reverse_action
from scale_nav.short_vln import windows
from scale_nav.transition import HORIZON, advance, make_transition
from scale_nav.waypoint import NEAR, directional_hint, targets
from scripts.train_waypoint import parser, run

__all__ = ["HORIZON", "batch", "bind", "evaluate", "make_transition"]


def bind(data, folder):
    if hasattr(data, "phrases"):
        return
    eps = load_episodes(data.source, instructions="diverse")
    bind_motion(data, eps)
    table = load_dict(folder / "diverse-umt5.pt")
    raw = torch.stack([table[e.instruction] for e in eps]).to(data.device)
    alt = transform_text(raw, data.fits["umt5"])
    data.phrases = torch.stack((data.texts["umt5"][data.commands], alt), 1)


def bind_motion(data, eps):
    """Validate the episode order and attach action labels independently of text features."""
    for e, r in zip(eps, data.rows, strict=True):
        if (e.episode_id, e.scene_id, len(e.positions)) != (r["key"], r["group"], r["frames"]):
            raise ValueError("Mismatched alternate caption")
    data.hints = torch.tensor(
        [
            [directional_hint(r["instruction"]), directional_hint(e.instruction)]
            for r, e in zip(data.rows, eps, strict=True)
        ],
        device=data.device,
    )
    data.goal = torch.as_tensor(np.concatenate([targets(e) for e in eps]), device=data.device)
    if len(data.goal) != len(data.ids) or data.goal[data.stop].abs().max() != 0:
        raise ValueError("Waypoint frame mismatch")
    physical = data.actions * data.std + data.mean
    data.reverse = (reverse_action(physical) - data.mean) / data.std
    # Meter/radian and body-origin mistakes invalidate both forward and inverse labels.
    train = torch.where(~data.stop & torch.isin(data.ids, data.train_ids))[0]
    drift = (advance(data.goal[train], physical[train]) - data.goal[train + 1]).norm(dim=-1)
    if not torch.isfinite(drift).all() or drift.max() > 0.001:
        raise ValueError("Demonstration motions disagree with local waypoint coordinates")
    data.val_windows = torch.as_tensor(windows(data.va), device=data.device)
    for ids, indices in [(data.train_ids, data.windows), (data.val_ids, data.val_windows)]:
        if (
            not torch.isin(data.ids[indices[:, 0]], ids).all()
            or (data.ids[indices] != data.ids[indices[:, :1]]).any()
        ):
            raise ValueError("Crossed episode or split boundary")


def lookahead(data, idx, ep):
    return torch.minimum(idx[:, 0] + HORIZON, data.starts[ep] + data.lengths[ep] - 1)


def batch(data, order):
    idx = data.windows[order]
    ep = data.ids[idx[:, 0]]
    variant = torch.randint(2, ep.shape, device=data.device)
    x = data.images["siglip"]
    inputs = (
        x[idx],
        x[lookahead(data, idx, ep)],
        data.phrases[ep, variant],
        data.hints[ep, variant],
        data.prev[idx],
        data.actions[idx[:, :-1]],
        data.reverse[idx[:, :-1]],
        data.goal[idx],
    )
    if data.residual:
        return (*inputs, data.actions[idx[:, :-1]] * data.std + data.mean)
    return inputs


@torch.inference_mode()
def evaluate(model, data, diagnose=False):
    model.eval()
    idx = data.eval_idx
    ids = data.ids[idx]
    first = idx == data.starts[ids]
    x = data.images["siglip"]
    z = torch.cat([model.encode(x[j]) for j in idx.split(512)])

    def predict(ep):
        out = [
            model.decode(
                z[j, None], data.phrases[ep[j], 1], data.hints[ep[j], 1], data.prev[idx[j], None]
            )[:3]
            for j in torch.arange(len(idx), device=data.device).split(512)
        ]
        return [torch.cat(v).squeeze(1) for v in zip(*out, strict=True)]

    pred, logits, intent = predict(ids)
    target = data.goal[idx]
    near = target.norm(dim=-1) <= NEAR
    tp = ((logits >= 0) & near).sum()
    error = (pred - target).norm(dim=-1)
    metrics = {
        "frames": len(idx),
        "episodes": int(first.sum()),
        "mean_error_m": error.mean().item(),
        "start_error_m": error[first].mean().item(),
        "near_error_m": error[near].mean().item(),
        "stop_precision": (tp / (logits >= 0).sum().clamp_min(1)).item(),
        "stop_recall": (tp / near.sum()).item(),
    }
    metrics["selection"] = (
        0.5 * metrics["mean_error_m"]
        + 0.3 * metrics["start_error_m"]
        + 0.2 * metrics["near_error_m"]
    )
    if diagnose:
        # Compare identical validation states. Permute whole action chunks across windows.
        w = data.val_windows
        indices = torch.searchsorted(idx, w)
        current, following = z[indices[:, :-1]], z[indices[:, 1:]]
        a = data.actions[w[:, :-1]]

        def mse(actions):
            forecasts = torch.cat(
                [
                    model.forecast(state, model.action_encoder(act))
                    for state, act in zip(current.split(512), actions.split(512), strict=True)
                ]
            )
            return F.mse_loss(forecasts, following).item()

        swapped, _, _ = predict(data.val_ids.roll(1)[torch.searchsorted(data.val_ids, ids)])
        metrics.update(
            transition_mse=mse(a),
            shuffled_action_mse=mse(a.roll(len(a) // 2, 0)),
            persistence_mse=F.mse_loss(current, following).item(),
            tangent_cos=F.cosine_similarity(intent[indices[:, :-1]], following - current, dim=-1)
            .mean()
            .item(),
            shuffled_start_error_m=(swapped[first] - target[first]).norm(dim=-1).mean().item(),
        )
    return metrics


if __name__ == "__main__":
    p = parser()
    p.description = __doc__
    p.add_argument("--text", type=Path, required=True)
    p.add_argument(
        "--residual",
        action="store_true",
        help="Residual latent prediction and metric motion consistency",
    )
    args = p.parse_args()
    if args.supervised_only and args.residual:
        p.error("Use --residual only with transition losses enabled")
    data = FullData(args.root, args.source, "simulation", ["sig-umt"])
    for seed in args.seeds:
        run(args, data, seed, transition=True)
