"""Single-view adaptation of open_solved_jepa visual_intact, with one fixed image goal."""

import torch
from torch import nn
from torch.nn import functional as F

from scale_nav.full_student import SpatialAdapter
from scale_nav.student_model import Student, _action_loss
from scale_nav.visual_features import WIDTH


def reverse_action(action):
    """Invert physical body-frame forward, right, clockwise displacement in the new frame."""
    x, y, a = action.unbind(-1)
    c, s = a.cos(), a.sin()
    return torch.stack((-c * x - s * y, s * x - c * y, -a), dim=-1)


def make_model(variant, seed=0):
    torch.manual_seed(seed)
    adapter = SpatialAdapter(WIDTH[variant])
    torch.manual_seed(seed + 8192)
    return ImageGoalPolicy(adapter)


class ImageGoalPolicy(nn.Module):
    def __init__(self, adapter):
        super().__init__()
        # Reuse the shared initialized layers of the VLN comparison, omitting both language heads.
        base = Student("jepa", encoder=adapter)
        for key in (
            "encoder",
            "projector",
            "action_encoder",
            "actor",
            "predictor",
            "pred_proj",
            "regularizer",
        ):
            setattr(self, key, getattr(base, key))
        self.stop_head = nn.Sequential(
            nn.Linear(768, 512), nn.LayerNorm(512), nn.GELU(), nn.Linear(512, 1)
        )

    def encode(self, x):
        return self.projector(self.encoder(x)).float()

    @staticmethod
    def goal_intent(z, goal):
        return (goal.detach() - z) / 5.0

    def stop_logits(self, z, goal):
        u = z.detach()
        g = goal.detach().expand_as(z)
        return self.stop_head(torch.cat([u, g, (g - u).abs()], -1)).squeeze(-1).float()

    def policy(self, z, goal, prev):
        intent = self.goal_intent(z, goal)
        mu, _ = self.actor(z, intent, self.action_encoder(prev).float())
        return mu.float(), self.stop_logits(z, goal)

    @torch.inference_mode()
    def act(self, current_tokens, goal_tokens, normalized_previous):
        if self.training:
            raise RuntimeError("Expected eval mode")
        current, goal = self.encode(torch.cat([current_tokens, goal_tokens])).chunk(2)
        mu, logits = self.policy(current[:, None], goal[:, None], normalized_previous[:, None])
        return mu[:, 0], logits[:, 0]

    def forward(self, images, goal_image, prev, action, stop, reverse, pos_weight):
        # Encode together to share batch-normalization statistics and prevent separate goal drift.
        b, t = images.shape[:2]
        if t != 4:
            raise ValueError("Expected four consecutive observations")
        h = self.encoder(torch.cat([images.flatten(0, 1), goal_image], dim=0))
        joint = self.projector(h).float()
        z = joint[: b * t].reshape(b, t, -1)
        goal = joint[b * t :, None].detach()
        curr, nxt = z[:, :-1], z[:, 1:]
        condition = self.action_encoder(action[:, :-1])
        predicted = self.predictor(curr, condition)
        predicted = self.pred_proj(predicted.flatten(0, 1)).reshape_as(curr)
        # The final observation in a window can be terminal. Other transitions are real.
        history = self.action_encoder(prev).float()
        states = torch.cat((z, curr, nxt.detach()), dim=1)
        intents = torch.cat((self.goal_intent(z, goal), nxt - curr, (curr - nxt).detach()), dim=1)
        histories = torch.cat((history, history[:, :-1], condition.float()), dim=1)
        mean, log_std = self.actor(states, intents, histories)
        mask = ~stop
        logits = self.stop_logits(z, goal)
        with torch.autocast(device_type=z.device.type, enabled=False):
            loss = {
                "forward": F.mse_loss(predicted.float(), nxt),
                "regularization": self.regularizer(h[: b * t].reshape_as(z), z)["loss"],
                "goal": _action_loss(mean[:, :t], log_std[:, :t], action, mask),
                "local": _action_loss(
                    mean[:, t : 2 * t - 1], log_std[:, t : 2 * t - 1], action[:, :-1], mask[:, :-1]
                ),
                "reverse": _action_loss(
                    mean[:, 2 * t - 1 :], log_std[:, 2 * t - 1 :], reverse, mask[:, :-1]
                ),
                "stop": F.binary_cross_entropy_with_logits(
                    logits, stop.float(), pos_weight=logits.new_tensor(pos_weight)
                ),
            }
        total = sum(v * (0.35 if k == "reverse" else 1.0) for k, v in loss.items())
        return {"loss": total, **loss}
