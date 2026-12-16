"""Frozen 4x4 spatial tokens plus one global token for matched JEPA ablations."""

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

WIDTH = {"resnet": 256, "siglip": 768, "dinov2": 768}
VARIANTS = {
    "nav0": ("resnet", "siglip"),
    "nav1": ("resnet", "umt5"),
    "nav2": ("siglip", "siglip"),
    "nav3": ("dinov2", "umt5"),
    "sig-umt": ("siglip", "umt5"),
    "dino-sig": ("dinov2", "siglip"),
}


class FrozenVision(nn.Module):
    def __init__(self, kind, models):
        super().__init__()
        self.kind = kind
        root = Path(models)
        if kind == "resnet":
            from torchvision.models import resnet18

            model = resnet18(weights=None)
            model.load_state_dict(
                torch.load(root / "resnet18-f37072fd.pth", map_location="cpu", weights_only=True)
            )
            self.trunk = nn.Sequential(*list(model.children())[:-3])
        elif kind == "siglip":
            from transformers import SiglipVisionModel

            self.trunk, info = SiglipVisionModel.from_pretrained(
                root / "siglip-base-patch16-224", local_files_only=True, output_loading_info=True
            )
        elif kind == "dinov2":
            from transformers import Dinov2Model

            self.trunk, info = Dinov2Model.from_pretrained(
                root / "dinov2-base", local_files_only=True, output_loading_info=True
            )
        else:
            raise ValueError(kind)
        if kind != "resnet" and (info["missing_keys"] or info["mismatched_keys"]):
            raise ValueError("Incomplete weights")
        mean, std = (
            ([0.5] * 3, [0.5] * 3)
            if kind == "siglip"
            else ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        )
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))
        self.requires_grad_(False).eval()

    @torch.no_grad()
    def forward(self, rgb):
        if rgb.dtype != torch.uint8 or rgb.ndim != 4 or rgb.shape[1] != 3:
            raise ValueError("Expected uint8 channels-first RGB")
        size = (144, 256) if self.kind == "resnet" else (224, 224)
        x = F.interpolate(
            rgb.float() / 255.0, size=size, mode="bilinear", align_corners=False, antialias=True
        )
        x = (x - self.mean) / self.std
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=rgb.is_cuda):
            out = self.trunk(x)
        if self.kind == "resnet":
            features = out.float()
            pooled = features.mean((-2, -1))
        else:
            tokens = out.last_hidden_state[:, int(self.kind == "dinov2") :].float()
            side = int(tokens.shape[1] ** 0.5)
            features = tokens.transpose(1, 2).reshape(len(x), WIDTH[self.kind], side, side)
            pooled = out.pooler_output.float()
        local = F.adaptive_avg_pool2d(features, (4, 4)).flatten(2).transpose(1, 2)
        return torch.cat((local, pooled[:, None]), dim=1).half()
