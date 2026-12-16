"""open_solved_jepa physical transitions with a reactive metric waypoint readout."""

import torch
from cka_losses import tangent_hybrid_loss
from models import TangentBundleMorphism
from torch import nn
from torch.nn import functional as F

from scale_nav.full_student import make_model
from scale_nav.student_model import _action_loss
from scale_nav.waypoint import NEAR

HORIZON = 5


def advance(point, motion):
    """Apply physical forward, right and clockwise action in a moving camera frame."""
    x, y = (point - motion[..., :2]).unbind(-1)
    a = motion[..., 2]
    return torch.stack((x * a.cos() + y * a.sin(), -x * a.sin() + y * a.cos()), -1)


def make_transition(seed, *, residual=False):
    student = make_model("sig-umt", seed)
    torch.manual_seed(12345 + seed)
    return TransitionWaypoint(student, residual=residual)


class TransitionWaypoint(nn.Module):
    def __init__(self, student, *, residual=False):
        super().__init__()
        self.residual = residual
        for k in (
            "encoder",
            "projector",
            "action_encoder",
            "actor",
            "predictor",
            "pred_proj",
            "regularizer",
        ):
            setattr(self, k, getattr(student, k))
        # The manipulation verb basis is inapplicable to navigation. Keep the
        # upstream seven slots, activating approach and signed egocentric side.
        basis = torch.zeros(770, 7)
        basis[768, 0] = basis[769, 1] = 1
        self.tangent_head = TangentBundleMorphism(siglip_dim=770, w_lex=basis, u_act=basis)
        self.decoder = nn.Sequential(
            nn.Linear(4 * 256, 512),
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

    def decode(self, z, text, hints, prev):
        """B x T state. Only the predicted tangent carries language to the readout."""
        side = hints[:, :1]
        language = torch.cat((text, torch.ones_like(side), side), -1)
        tangent, fiber = self.tangent_head(
            z.flatten(0, 1), language.repeat_interleave(z.size(1), 0), detach_state=True
        )
        m = tangent.float().reshape_as(z)
        direction = F.layer_norm(m, (256,))
        history = self.action_encoder(prev).float()
        # A missing previous command shouldn't preclude predicting the waypoint.
        keep = F.dropout(torch.ones_like(history[..., :1]), p=0.5, training=self.training)
        features = torch.cat([z, direction, z * direction, history * keep], -1)
        out = self.decoder(features).float()
        return (
            out[..., :2] * self.scale + self.center,
            out[..., 2],
            m,
            fiber.reshape(*z.shape[:2], -1),
            history,
        )

    def forecast(self, current, condition):
        h = self.predictor(current, condition)
        change = self.pred_proj(h.flatten(0, 1)).float().reshape_as(current)
        return current + 0.2 * change if self.residual else change

    def forward(self, images, future, text, hints, prev, action, reverse, goal, motion=None):
        # Three real transitions per four-frame training window. No future at inference.
        b, t = images.shape[:2]
        h = self.encoder(images.flatten(0, 1))
        z = self.projector(h).float().reshape(b, t, -1)
        with torch.no_grad():
            endpoint = self.encode(future)
        pred, logits, m, fiber, history = self.decode(z, text, hints, prev)
        current, following = z[:, :-1], z[:, 1:]
        u = self.action_encoder(action)
        forecast = self.forecast(current, u)
        local = following - current
        toward = (endpoint[:, None] - current) / HORIZON
        intent = m[:, :-1]
        past = history[:, :-1]
        mu, log_std = self.actor(
            torch.cat((current, current, following.detach(), current.detach())),
            torch.cat((local, toward, -local.detach(), intent)),
            torch.cat((past, past, u, past)),
        )
        with torch.autocast(device_type=z.device.type, enabled=False):
            mask = torch.ones_like(action[..., 0], dtype=torch.bool)
            nll = [
                _action_loss(a, s, label, mask)
                for a, s, label in zip(
                    mu.chunk(4), log_std.chunk(4), (action, action, reverse, action), strict=True
                )
            ]
            grounded = tangent_hybrid_loss(
                pred_m=intent.flatten(0, 1),
                target_dz=local.detach().flatten(0, 1),
                sem_fiber=fiber[:, :-1].flatten(0, 1),
                w_cos=1.0,
                w_l1=2.0,
                w_norm=1.0,
                w_cka=0.6,
                w_pair=0.5,
            )["loss"]
            waypoint = F.smooth_l1_loss(pred / self.scale, goal / self.scale, beta=0.3)
            stop = F.binary_cross_entropy_with_logits(logits, (goal.norm(dim=-1) <= NEAR).float())
            forward = F.mse_loss(forecast, following)
            reg = self.regularizer(h.reshape_as(z), z)["loss"]
            transition = forward + reg + nll[0] + 0.6 * nll[1] + 0.4 * nll[2] + grounded + nll[3]
            extra = {}
            if self.residual:
                # Motion supervision during training only. No filtering or odometry online.
                propagated = advance(pred[:, :-1], motion)
                extra["consistency"] = F.smooth_l1_loss(propagated, pred[:, 1:], beta=0.1)
                transition = transition + 2 * extra["consistency"]
        return {
            "loss": 4 * waypoint + stop + transition,
            **extra,
            "waypoint": waypoint,
            "stop": stop,
            "forward": forward,
            "reg": reg,
            "local": nll[0],
            "goal": nll[1],
            "reverse": nll[2],
            "tangent": grounded,
            "coupling": nll[3],
        }
