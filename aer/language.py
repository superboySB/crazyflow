"""Compute one frozen SigLIP vector per distinct instruction. No text tower in the flight loop."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

TEMPLATES = (
    "fly to the {} door",
    "go to the {} door",
    "approach the {} door",
    "hover in front of the {} door",
    "navigate to the {} door",
    "move towards the {} door",
    "please fly up to the {} door",
    "stop by the {} door",
)
COLORS = ("red", "blue")


def prompts() -> list[str]:
    """Keep template and colour indices stable across training and evaluation."""
    return [template.format(color) for template in TEMPLATES for color in COLORS]


def encode(commands: list[str], path: Path, device: str = "cpu") -> torch.Tensor:
    """Use only the frozen SigLIP text tower to embed the small command set."""
    import torch
    from transformers import SiglipTextModel, SiglipTokenizer

    tokenizer = SiglipTokenizer.from_pretrained(path, local_files_only=True)
    model, info = SiglipTextModel.from_pretrained(
        path, local_files_only=True, output_loading_info=True
    )
    if info["missing_keys"] or info["mismatched_keys"]:
        raise ValueError("Missing text weights")
    model.requires_grad_(False).to(device).eval()
    print(
        "Frozen SigLIP text",
        sum(p.numel() for p in model.parameters()),
        file=sys.stderr,
        flush=True,
    )
    with torch.inference_mode():
        batch = tokenizer(
            commands, padding="max_length", max_length=64, truncation=True, return_tensors="pt"
        )
        vec = model(**batch.to(device)).pooler_output.float().cpu()
        return torch.nn.functional.normalize(vec, dim=-1)


if __name__ == "__main__":
    import torch

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=Path("/nav/models/siglip-base-patch16-224"))
    p.add_argument("--out", type=Path, default=Path("/nav/runs/prompts.pt"))
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    v = encode(prompts(), a.model, a.device)
    print("Same template red / blue cosine", (v[::2] * v[1::2]).sum(1))
    a.out.parent.mkdir(exist_ok=True, parents=True)
    torch.save({"commands": prompts(), "vectors": v}, a.out)
