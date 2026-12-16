"""Count released ScaleNav tensors, LIBERO model modules, and VLN variants without downloading weights."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import torch
from models import UnifiedPlatonicJEPA
from safetensors import safe_open

from scale_nav.full_student import make_model
from scale_nav.student_model import Student
from scale_nav.visual_features import FrozenVision


def count_checkpoint(path, depth=1):
    counts = Counter()
    if path.suffix == ".safetensors":
        with safe_open(path, framework="pt", device="cpu") as f:
            for name in f.keys():  # noqa: SIM118 - safetensors reader
                counts[".".join(name.split(".")[:depth])] += math.prod(
                    f.get_slice(name).get_shape()
                )
    else:
        state = torch.load(path, map_location="meta", weights_only=True)
        for name, x in state.items():
            counts[".".join(name.split(".")[:depth])] += x.numel()
    return {"total": sum(counts.values()), "components": dict(sorted(counts.items()))}


def count_module(model):
    parts = {k: sum(p.numel() for p in v.parameters()) for k, v in model.named_children()}
    total = sum(p.numel() for p in model.parameters())
    assert total == sum(parts.values())
    return {"total": total, "components": parts}


def count(models):
    wan = models / "Wan2.2-TI2V-5B"
    data = {
        "scalenav": count_checkpoint(
            models / "ScaleNav/transformer/diffusion_pytorch_model.safetensors"
        ),
        "umt5": count_checkpoint(wan / "models_t5_umt5-xxl-enc-bf16.pth"),
        "vae": count_checkpoint(wan / "Wan2.2_VAE.pth"),
        "siglip": count_checkpoint(models / "siglip-base-patch16-224/model.safetensors"),
    }
    torch.manual_seed(0)
    jepa = UnifiedPlatonicJEPA(pretrained_backbone=False)
    data["open_solved_jepa"] = count_module(jepa)
    data["dual_view_encoder"] = count_module(jepa.encoder)
    data["platonic_intact_active"] = (
        data["open_solved_jepa"]["total"] - data["open_solved_jepa"]["components"]["frame_head"]
    )
    for kind in ["bc", "jepa"]:
        data["student_" + kind] = count_module(Student(kind))
    for kind in ["resnet", "siglip", "dinov2"]:
        data["frozen_" + kind] = sum(p.numel() for p in FrozenVision(kind, models).parameters())
    for name in ["nav0", "nav2"]:
        data["full_" + name] = count_module(make_model(name))
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    print(json.dumps(count(parser.parse_args().models), indent=2))
