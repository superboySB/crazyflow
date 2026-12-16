"""Single-camera NAV0 adaptation of open_solved_jepa's platonic_intact.

Add open_solved_jepa/src and SADL/src/model to PYTHONPATH. Both variants
use SADL's projector, action embedder and Gaussian actor. Only JEPA trains
the predictor, local action path and hybrid tangent/capacity objectives.
"""

from pathlib import Path

import torch
import torch.nn.functional as F
from cka_losses import OfficialSADLRegularizer, tangent_hybrid_loss
from module import MLP, ARPredictor, Embedder, IntentActionActor
from torch import Tensor, nn
from torchvision.models import resnet18


class SpatialSoftmax(nn.Module):
    """Expected x and y in [-1, 1] for each feature map, including rectangular maps."""

    def __init__(self):
        super().__init__()
        self.log_temp = nn.Parameter(torch.zeros(()))

    def forward(self, features: Tensor) -> Tensor:
        height, width = features.shape[-2:]
        temperature = self.log_temp.exp().clamp(0.05, 10.0)
        weights = (features.float().flatten(2) / temperature).softmax(-1).view_as(features)
        x = torch.linspace(-1, 1, width, device=features.device)
        y = torch.linspace(-1, 1, height, device=features.device)
        return torch.cat(((weights.sum(-2) * x).sum(-1), (weights.sum(-1) * y).sum(-1)), dim=-1)


class NavSpatialEncoder(nn.Module):
    """ResNet-18 through layer3 with 64 keypoints and 256 pooled features."""

    def __init__(self, backbone_path: str | Path | None):
        super().__init__()
        net = resnet18(weights=None)
        if backbone_path is not None:
            net.load_state_dict(torch.load(backbone_path, map_location="cpu", weights_only=True))
        self.trunk = nn.Sequential(
            net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2
        )
        self.layer3 = net.layer3
        self.keypoints = nn.Sequential(nn.Conv2d(128, 64, 1), SpatialSoftmax())
        self.fuse = nn.Sequential(
            nn.Linear(384, 512), nn.LayerNorm(512), nn.GELU(), nn.Linear(512, 256)
        )
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, rgb: Tensor) -> Tensor:
        local = self.trunk((rgb.float() / 255 - self.mean) / self.std)
        pooled = self.layer3(local).mean((-2, -1))
        return self.fuse(torch.cat((self.keypoints(local), pooled), -1))


def _action_loss(mean: Tensor, log_std: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    """open_solved_jepa action_nll, excluding terminal labels from both terms."""
    mean, log_std = mean.float(), log_std.float()
    target = target.float().masked_fill(~mask[..., None], 0)
    nll = 0.5 * ((mean - target).square() * (-2 * log_std).exp() + 2 * log_std)
    robust = F.smooth_l1_loss(mean, target, beta=0.02, reduction="none")
    per_action = (0.25 * nll + 2.5 * robust).mean(-1)
    return (per_action * mask).sum() / mask.sum().clamp_min(1)


class Student(nn.Module):
    """Reactive VLN with normalized previous/target actions and cached SigLIP text."""

    def __init__(
        self,
        kind: str = "jepa",
        backbone_path: str | Path | None = None,
        *,
        encoder=None,
        language_scale: float = 1.0,
    ):
        super().__init__()
        if kind not in {"bc", "jepa"}:
            raise ValueError(f"Unknown student kind: {kind}")
        self.kind = kind
        self.encoder = NavSpatialEncoder(backbone_path) if encoder is None else encoder
        self.language_scale = language_scale
        self.projector = MLP(256, 1024, 256, norm_fn=nn.BatchNorm1d)
        self.action_encoder = Embedder(input_dim=3, emb_dim=256)
        self.actor = IntentActionActor(
            embed_dim=256,
            action_emb_dim=256,
            action_dim=3,
            hidden_dim=1024,
            depth=3,
            feature_layout="four_slot",
        )
        self.intent_head = nn.Sequential(
            nn.Linear(256 + 768, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, 256),
        )
        self.stop_head = nn.Sequential(
            nn.Linear(256 + 256 + 768, 512), nn.LayerNorm(512), nn.GELU(), nn.Linear(512, 1)
        )
        if kind == "jepa":
            self.predictor = ARPredictor(
                num_frames=3,
                depth=4,
                heads=8,
                mlp_dim=1024,
                input_dim=256,
                hidden_dim=256,
                output_dim=256,
                dim_head=32,
                dropout=0.05,
            )
            self.pred_proj = MLP(256, 1024, 256, norm_fn=nn.BatchNorm1d)
            self.regularizer = OfficialSADLRegularizer(sigreg_weight=0.08, sadl_weight=0.08)

    def _policy(self, z: Tensor, text: Tensor, history: Tensor):
        # Both the intent input and the actor's direct state slot are detached in JEPA.
        state = z.detach() if self.kind == "jepa" else z
        language = self.language_scale * F.normalize(text.detach().float(), dim=-1)[:, None].expand(
            -1, z.size(1), -1
        )
        intent = self.intent_head(torch.cat((state, language), -1))
        mean, log_std = self.actor(state.float(), intent.float(), history.float())
        stop_features = torch.cat((state.detach(), intent.detach(), language), -1)
        logits = self.stop_head(stop_features).squeeze(-1)
        return mean.float(), log_std.float(), logits.float(), intent

    @torch.inference_mode()
    def act(self, rgb: Tensor, text: Tensor, prev: Tensor) -> tuple[Tensor, Tensor]:
        """Run in eval mode on a single observation per environment."""
        if self.training:
            raise RuntimeError("Call eval() before act() to freeze BatchNorm statistics")
        z = self.projector(self.encoder(rgb))
        mean, _, logits, _ = self._policy(z[:, None], text, self.action_encoder(prev[:, None]))
        return mean[:, 0], logits[:, 0]

    def forward(
        self,
        rgb: Tensor,
        text: Tensor,
        prev: Tensor,
        action: Tensor,
        mask: Tensor,
        stop: Tensor,
        pos_weight: float,
    ) -> dict[str, Tensor]:
        """Four real frames per sample. Only the last may be a terminal observation."""
        batch, frames = rgb.shape[:2]
        if frames != 4:
            raise ValueError("Expected a window of four consecutive frames")
        h = self.encoder(rgb.flatten(0, 1))
        z = self.projector(h).reshape(batch, frames, 256)
        history = self.action_encoder(prev)
        mean, log_std, logits, intent = self._policy(z, text, history)
        losses = {
            "action_language_loss": _action_loss(mean, log_std, action, mask),
            "stop_loss": F.binary_cross_entropy_with_logits(
                logits, stop.float(), pos_weight=logits.new_tensor(pos_weight)
            ),
        }
        if self.kind == "jepa":
            # Three observed transitions. No action is needed after the last frame.
            current = z[:, :-1].float()
            following = z[:, 1:].float()
            delta = following - current
            condition = self.action_encoder(action[:, :-1])
            prediction = self.predictor(current, condition)
            predicted_z = self.pred_proj(prediction.flatten(0, 1)).reshape_as(current)
            losses["forward_loss"] = F.mse_loss(predicted_z.float(), following)
            local_mean, local_std = self.actor(current, delta, history[:, :-1].float())
            losses["action_local_loss"] = _action_loss(
                local_mean, local_std, action[:, :-1], mask[:, :-1]
            )
            with torch.autocast(device_type=z.device.type, enabled=False):
                losses["tangent_loss"] = tangent_hybrid_loss(
                    intent[:, :-1].flatten(0, 1).float(),
                    delta.detach().flatten(0, 1),
                    w_cos=1.0,
                    w_l1=2.0,
                    w_norm=1.0,
                    w_cka=0.6,
                    w_pair=0.5,
                )["loss"]
                losses["regularization_loss"] = self.regularizer(h.reshape_as(z), z)["loss"]
        return {"loss": sum(losses.values()), **losses, "mean": mean, "stop_logits": logits, "z": z}
