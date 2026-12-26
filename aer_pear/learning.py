"""PEAR's group normalization, variance filter and score-centered token objective."""

from __future__ import annotations

import torch


def advantages(rewards: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Group members must be sampled independently from the very same reset."""
    if rewards.ndim != 2 or rewards.shape[1] < 2 or not torch.isfinite(rewards).all():
        raise ValueError("Expected finite [number of starts, draws per start >= 2] scores")
    sigma, mean = torch.std_mean(rewards, dim=-1, correction=1, keepdim=True)
    return (rewards - mean) / (sigma + 1e-6), sigma[:, 0] > 0


def centered(logp, tokens, ids, probs, full=False):
    """Signed score per sampled token before multiplying by the trajectory advantage.

    q is the sampler distribution. On a grammar slot the retained set is the
    complete support. For free language use the top 32 and account for the tail.
    """
    logp = logp.float()
    selected = logp.gather(-1, tokens.long().unsqueeze(-1)).squeeze(-1)
    head = logp if full else logp.gather(-1, ids)
    with torch.no_grad():
        p = head.exp()
        q = probs.float()
        ratio = (
            1
            if full
            else (1 - q.sum(-1, keepdim=True)).clamp_min(1e-6)
            / (1 - p.sum(-1, keepdim=True)).clamp_min(1e-6)
        )
        offset = q - ratio * p
    return selected - (head * offset).sum(-1)


def outcome(row, result, kind):
    """No shaping term participates in evaluation success or the model input."""
    if kind == "binary":
        return float(result["reward"])
    if kind != "progress":
        raise ValueError(kind)
    info = result["metrics"]
    start = info["reference_distance_m"]
    progress = max(-1, min(1, (start - info["final_distance_m"]) / start))
    return (
        float(info["success"])
        + 0.25 * info["spl"]
        + 0.35 * progress
        - 0.20 * (result["reason"] == "collision")
        - 0.05 * result["step"] / 100
    )
