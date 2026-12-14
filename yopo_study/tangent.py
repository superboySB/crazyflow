"""Adapted from open_solved_jepa@06d9d05/src/cka_losses.py, MIT.

Copyright (c) 2026 Anonymous Authors. See LICENSE-open_solved_jepa.
The CKA below uses centered batch Gram matrices for 960-dimensional latents.
"""

import torch
import torch.nn.functional as F


def linear_cka(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Compute centered linear CKA through the two sample-space Gram matrices."""
    x = x.float() - x.float().mean(0)
    y = y.float() - y.float().mean(0)
    k, h = x @ x.T, y @ y.T
    scale = k.square().sum().clamp_min(eps).sqrt() * h.square().sum().clamp_min(eps).sqrt()
    return ((k * h).sum() / (scale + eps)).clamp(0.0, 1.0)


def tangent_hybrid_loss(
    pred_m: torch.Tensor,
    target_dz: torch.Tensor,
    sem_fiber: torch.Tensor | None = None,
    w_cos: float = 1.0,
    w_l1: float = 1.0,
    w_norm: float = 0.5,
    w_cka: float = 0.5,
    w_pair: float = 0.5,
    eps: float = 1e-6,
) -> dict[str, torch.Tensor]:
    """Platonic INTACT `siglip_cka_delta_hybrid` tangent-space loss.

    Aligns predicted tangent vectors `pred_m` in T_{z_t} M_z to physical tangent
    displacements `target_dz = z_{t+tau} - z_t` in direction (cosine), magnitude
    (tangent velocity norm), relational Gram geometry (linear CKA), and pairwise
    antonym/relational differences.
    """
    pm = pred_m.float()
    dz = target_dz.float()

    dz_norm = dz.norm(dim=-1)
    pm_norm = pm.norm(dim=-1)
    valid = dz_norm > 1e-4

    if valid.any():
        cos_sim = F.cosine_similarity(pm[valid], dz[valid], dim=-1, eps=eps)
        loss_cos = (1.0 - cos_sim).mean()
        mean_cos = cos_sim.mean().detach()
    else:
        loss_cos = pm.sum() * 0.0
        mean_cos = torch.zeros((), device=pm.device)

    loss_l1 = F.smooth_l1_loss(pm, dz, beta=0.05)
    loss_norm = F.smooth_l1_loss(pm_norm, dz_norm, beta=0.05)

    # Relational Gram alignment via CKA on tangent vectors & semantic fiber
    cka_m = linear_cka(pm, dz, eps=eps)
    loss_cka = 1.0 - cka_m
    if sem_fiber is not None:
        cka_sem = linear_cka(sem_fiber.float(), dz, eps=eps)
        loss_cka = 0.5 * loss_cka + 0.5 * (1.0 - cka_sem)
    else:
        cka_sem = cka_m

    # Pairwise tangent difference alignment (shifted batch pairs)
    pm_diff = pm - torch.roll(pm, shifts=1, dims=0)
    dz_diff = dz - torch.roll(dz, shifts=1, dims=0)
    diff_valid = dz_diff.norm(dim=-1) > 1e-4
    if diff_valid.any():
        loss_pair = (
            1.0 - F.cosine_similarity(pm_diff[diff_valid], dz_diff[diff_valid], dim=-1, eps=eps)
        ).mean()
    else:
        loss_pair = pm.sum() * 0.0

    total = (
        w_cos * loss_cos
        + w_l1 * loss_l1
        + w_norm * loss_norm
        + w_cka * loss_cka
        + w_pair * loss_pair
    )
    return {
        "loss": total,
        "cos": mean_cos,
        "cka": cka_m.detach(),
        "cka_sem": cka_sem.detach(),
        "loss_cos": loss_cos.detach(),
        "loss_l1": loss_l1.detach(),
        "loss_norm": loss_norm.detach(),
        "loss_pair": loss_pair.detach(),
    }
