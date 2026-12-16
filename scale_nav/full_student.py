"""Single-camera encoder swaps and instruction-conditioned latent prediction."""

import torch
from cka_losses import tangent_hybrid_loss
from torch import nn
from torch.nn import functional as F

from scale_nav.student_model import SpatialSoftmax, Student
from scale_nav.visual_features import VARIANTS, WIDTH


class SpatialAdapter(nn.Module):
    """Trainable projection of a 4x4 grid and a global token, identical layout for all trunks."""

    def __init__(self, dim):
        super().__init__()
        self.local = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 64))
        self.spatial = SpatialSoftmax()
        self.global_proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 256))
        self.fuse = nn.Sequential(
            nn.Linear(384, 512), nn.LayerNorm(512), nn.GELU(), nn.Linear(512, 256)
        )

    def forward(self, tokens):
        tokens = tokens.float()
        local = self.local(tokens[:, :16]).transpose(1, 2).reshape(-1, 64, 4, 4)
        xy = self.spatial(local)
        global_token = self.global_proj(tokens[:, 16])
        return self.fuse(torch.cat([xy, global_token], dim=-1))


def make_model(variant, seed=0, kind="jepa"):
    visual, _ = VARIANTS[variant]
    torch.manual_seed(seed)
    encoder = SpatialAdapter(WIDTH[visual])
    # Matched shared-module initialization, including between different token widths.
    torch.manual_seed(seed + 8192)
    return Student(kind, encoder=encoder, language_scale=16.0)


@torch.no_grad()
def fit_text(features):
    """Fit on unique training commands only, never sample validation or benchmark embeddings."""
    features = F.normalize(features.float(), dim=-1)
    center = features.mean(0)
    if features.shape[-1] == 768:
        directions = torch.eye(768, device=features.device)
    else:
        # Equal-width text input without a trainable UMT5-only bottleneck.
        with torch.random.fork_rng(devices=[features.device.index] if features.is_cuda else []):
            torch.manual_seed(2026)
            _, _, v = torch.pca_lowrank(features - center, q=800, niter=4, center=False)
            directions = v[:, :768].contiguous()
    return {"center": center, "directions": directions}


def transform_text(x, fit):
    return F.normalize((F.normalize(x.float(), dim=-1) - fit["center"]) @ fit["directions"], dim=-1)


def visual_pretrain(model, images, text, ids):
    """Learn displacements on action-free videos. Do not invent controls or STOP labels."""
    b, t = images.shape[:2]
    h = model.encoder(images.flatten(0, 1))
    z = model.projector(h).reshape(b, t, 256).float()
    target = z[:, -1] - z[:, 0]
    scaled = model.language_scale * F.normalize(text.float(), dim=-1)
    pred = model.intent_head(torch.cat((z[:, 0].detach(), scaled), dim=1))
    with torch.autocast(device_type=z.device.type, enabled=False):
        # Multi-positive, so two segments with the exact same command are not negatives.
        sim = F.normalize(pred.float(), dim=-1) @ F.normalize(target, dim=-1).T / 0.1
        same = ids[:, None].eq(ids[None]).float()
        labels = same / same.sum(1, keepdim=True)
        match = (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels)) * 0.5
        tangent = tangent_hybrid_loss(
            pred.float(), target.detach(), w_cos=1.0, w_l1=2.0, w_norm=1.0, w_cka=0.6, w_pair=0.5
        )["loss"]
        reg = model.regularizer(h.reshape_as(z), z)["loss"]
    return {
        "loss": match + tangent + reg,
        "match": match,
        "tangent": tangent,
        "regularization": reg,
    }
