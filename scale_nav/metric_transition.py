"""Metric goal readout for action-conditioned single-view JEPA transitions."""

import torch
from torch import nn
from torch.nn import functional as F

from scale_nav.full_student import make_model
from scale_nav.transition import TransitionWaypoint
from scale_nav.waypoint import NEAR


class SpatialState(nn.Module):
    """Keep the location of all 4x4 cells alongside the global camera features."""

    def __init__(self, width=768):
        super().__init__()
        self.local = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 48), nn.GELU())
        self.global_proj = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 256), nn.GELU())
        self.merge = nn.Sequential(
            nn.LayerNorm(1024),
            nn.Dropout(0.15),
            nn.Linear(1024, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, 256),
        )

    def forward(self, x):
        x = x.float()
        return self.merge(
            torch.cat([self.local(x[:, :16]).flatten(1), self.global_proj(x[:, 16])], -1)
        )


class ColumnState(nn.Module):
    """Fuse each pair of features, preserving lateral positions under height changes."""

    def __init__(self, drop):
        super().__init__()
        self.local = nn.Sequential(
            nn.Linear(1536, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(drop)
        )
        self.vert = nn.Linear(128, 4)
        self.global_proj = nn.Sequential(nn.Linear(1536, 256), nn.LayerNorm(256), nn.GELU())
        self.merge = nn.Sequential(
            nn.LayerNorm(1280),
            nn.Dropout(drop),
            nn.Linear(1280, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, 256),
        )

    def forward(self, tokens):
        x = F.layer_norm(tokens.float().reshape(-1, 17, 2, 768), (768,)).flatten(2)
        local = self.local(x[:, :16]).reshape(-1, 4, 4, 128)
        scores = self.vert(local).float().softmax(dim=1)
        weighted = (local.reshape(-1, 4, 4, 4, 32) * scores[..., None]).sum(1).flatten(1)
        context = local.amax(dim=1).flatten(1)
        return self.merge(torch.cat([weighted, context, self.global_proj(x[:, 16])], -1))


class MetricTransition(TransitionWaypoint):
    """A single RGB view, optionally with one angle relative to the initial instruction."""

    def __init__(
        self, seed, *, dual=False, compass=False, centered=False, columns=False, dropout=0.15
    ):
        student = make_model("sig-umt", seed)
        torch.manual_seed(21000 + seed)
        super().__init__(student, residual=True)
        self.encoder = SpatialState(1536 if dual else 768)
        if columns:
            if not dual:
                raise ValueError("Column features need both towers")
            self.encoder = ColumnState(dropout)
        self.compass = compass
        self.centered = centered
        if centered:
            from centered_osj.src.models import CenteredTangentAlignHead

            self.tangent_head = CenteredTangentAlignHead()
        self.context = nn.Sequential(nn.Linear(4, 64), nn.GELU(), nn.Linear(64, 256))
        self.radius = nn.Sequential(
            nn.Linear(1024, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, 1)
        )

    def inference_only(self):
        """Drop all training-only blocks. The metric readout never sees previous actions."""
        for name in ("predictor", "pred_proj", "actor", "regularizer", "action_encoder"):
            setattr(self, name, nn.Identity())
        return self.eval().requires_grad_(False)

    def decode(self, z, text, hints, prev):
        b, t, _ = z.shape
        side = hints[:, 0, :1]
        command = torch.cat((text, torch.ones_like(side), side), -1)
        if self.centered:
            # The upstream centered alignment variant uses no direction lexicon.
            command = text
            hints = torch.cat([torch.zeros_like(hints[..., :2]), hints[..., 2:]], -1)
        tangent, fiber = self.tangent_head(
            z.flatten(0, 1), command.repeat_interleave(t, 0), detach_state=True
        )
        m = tangent.float().reshape_as(z)
        direction = F.layer_norm(m, (256,))
        alpha = hints[..., 2] if self.compass else torch.zeros_like(hints[..., 2])
        # The history embedding is used only by the inverse dynamics training losses.
        # Neither the waypoint nor the STOP head can copy the previous speed.
        context = torch.stack([hints[..., 0], hints[..., 1], alpha.sin(), alpha.cos() - 1], -1)
        features = torch.cat((z, direction, z * direction, self.context(4 * context).float()), -1)
        out = self.decoder(features).float()
        xy = out[..., :2] * self.scale + self.center
        distance = F.softplus(self.radius(features).float()[..., 0])
        logits = out[..., 2] + (NEAR - distance) * 2
        return xy, logits, m, fiber.reshape(b, t, -1), self.action_encoder(prev).float()

    def forward(
        self,
        images,
        future,
        text,
        hints,
        prev,
        action,
        reverse,
        goal,
        motion,
        anchors,
        anchor_hint,
        anchor_goal,
    ):
        terms = super().forward(images, future, text, hints, prev, action, reverse, goal, motion)
        b, n = anchors.shape[:2]
        z = self.encode(anchors.flatten(0, 1)).reshape(b, n, -1)
        pred, logits, *_ = self.decode(z, text, anchor_hint, prev[:, :n])
        with torch.autocast(device_type=z.device.type, enabled=False):
            dist = anchor_goal.norm(dim=-1)
            # Balance start bearings and approach/arrival transitions independently of flight length.
            anchor = F.smooth_l1_loss(pred / self.scale, anchor_goal / self.scale, beta=0.3)
            bearing = (1 - F.cosine_similarity(pred[:, 0], anchor_goal[:, 0], dim=-1)).mean()
            arrival = F.binary_cross_entropy_with_logits(logits, (dist <= NEAR).float())
            progress = F.smooth_l1_loss(pred.norm(dim=-1).diff(dim=1), dist.diff(dim=1), beta=0.25)
            aux = terms["loss"] - 4 * terms["waypoint"] - terms["stop"] - 2 * terms["consistency"]
            supervised = (
                4 * terms["waypoint"] + terms["stop"] + 2 * anchor + 0.8 * bearing + 0.4 * arrival
            )
        return {
            **terms,
            "anchor": anchor,
            "bearing": bearing,
            "arrival": arrival,
            "progress": progress,
            "supervised": supervised,
            "dynamics": aux,
            "loss": supervised + 0.35 * aux + 0.65 * terms["consistency"] + 0.25 * progress,
        }


def load_policy(checkpoint, *, keep_predictor=False):
    net = MetricTransition(
        checkpoint["seed"],
        dual=checkpoint["dual"],
        compass=checkpoint["compass"],
        centered=checkpoint.get("centered", False),
        columns=checkpoint.get("columns", False),
    )
    if checkpoint.get("inference_only", False):
        if keep_predictor:
            raise ValueError("One-step forecasting requires training weights")
        net.inference_only()
    net.load_state_dict(checkpoint["model"], strict=True)
    if keep_predictor:
        return net.eval().requires_grad_(False)
    return net.inference_only()
