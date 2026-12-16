"""Predict a straight-line body-frame endpoint with no obstacle or map inputs."""

import re

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scale_nav.data import habitat_yaw
from scale_nav.full_student import make_model

NEAR = 0.75


def targets(ep):
    """Relative endpoint in each observation frame, independent of intervening detours."""
    yaw = habitat_yaw(ep.quats)
    s, c = np.sin(yaw), np.cos(yaw)
    x, _, z = (ep.body_positions[-1] - ep.body_positions).T
    return np.stack((-s * x - c * z, c * x - s * z), 1).astype(np.float32)


def directional_hint(text):
    # Explicit egocentric clauses only. Object-object relations are not body directions.
    m = re.search(r"\b(?:front[ -]|on (?:your|the) )(left|right)\b", text.lower())
    if m:
        return [-1.0 if m.group(1) == "left" else 1.0, 1.0]
    return [0.0, 0.0]


def make_waypoint(seed):
    student = make_model("sig-umt", seed)
    torch.manual_seed(12345 + seed)
    return WaypointJEPA(student)


class WaypointJEPA(nn.Module):
    """JEPA predicts future latents and conditional goal displacement, not motor labels."""

    def __init__(self, student):
        super().__init__()
        for k in (
            "encoder",
            "projector",
            "intent_head",
            "action_encoder",
            "predictor",
            "pred_proj",
            "regularizer",
        ):
            setattr(self, k, getattr(student, k))
        self.lang = nn.Sequential(nn.Linear(768, 128), nn.LayerNorm(128), nn.GELU())
        self.decoder = nn.Sequential(
            nn.Linear(256 * 3 + 128 + 4, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 3),
        )
        self.register_buffer("scale", torch.tensor([2.0, 1.0]))
        self.register_buffer("center", torch.tensor([2.0, 0.0]))

    def encode(self, tokens):
        return self.projector(self.encoder(tokens)).float()

    def decode(self, z, first, text, hints, yaw):
        language = 16.0 * F.normalize(text.float(), dim=-1)
        intent = self.intent_head(torch.cat((z, language), -1)).float()
        condition = torch.cat((4 * hints, 4 * yaw.sin(), 4 * (yaw.cos() - 1)), dim=-1)
        features = torch.cat([z, first, intent, self.lang(language).float(), condition], -1)
        raw = self.decoder(features).float()
        return raw[..., :2] * self.scale + self.center, raw[..., 2], intent

    def forward(self, images, first, last, text, hints, yaw, action, goal):
        batch, frames = images.shape[:2]
        h = self.encoder(torch.cat((images.flatten(0, 1), first, last)))
        all_z = self.projector(h).float()
        z = all_z[: batch * frames].reshape(batch, frames, -1)
        initial, final = all_z[batch * frames :].chunk(2)
        # Auxiliary reset query for every trajectory window. No action history in the head.
        query = torch.cat((z, initial[:, None]), 1)
        a = initial[:, None].expand_as(query)
        pred, logits, intent = self.decode(
            query,
            a,
            text[:, None].expand(-1, frames + 1, -1),
            hints[:, None].expand(-1, frames + 1, -1),
            yaw,
        )
        forward = self.predictor(z[:, :-1], self.action_encoder(action))
        forecast = self.pred_proj(forward.flatten(0, 1)).reshape_as(z[:, :-1])
        with torch.autocast(device_type=z.device.type, enabled=False):
            diff = (pred - goal) / self.scale
            cost = F.smooth_l1_loss(diff, torch.zeros_like(diff), beta=0.3, reduction="none")
            near = goal.norm(dim=-1) <= NEAR
            tgt = (final[:, None] - query).detach()
            terms = {
                "waypoint": cost.mean(),
                "start": cost[:, -1].mean(),
                "stop": F.binary_cross_entropy_with_logits(
                    logits[:, :frames], near[:, :frames].float()
                ),
                "forward": F.mse_loss(forecast.float(), z[:, 1:].detach()),
                "endpoint": F.smooth_l1_loss(intent, tgt)
                + 1
                - F.cosine_similarity(intent, tgt, dim=-1).mean(),
                "reg": self.regularizer(h[: batch * frames].reshape_as(z), z)["loss"],
            }
        loss = (
            4 * terms["waypoint"]
            + terms["start"]
            + terms["stop"]
            + 0.3 * terms["forward"]
            + 0.25 * terms["endpoint"]
            + terms["reg"]
        )
        return {"loss": loss, **terms}
