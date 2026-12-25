"""Inspect Aer-JEPA and the frozen SigLIP text tower without loading any checkpoints."""

from __future__ import annotations

import argparse
import json

import torch
from torch import nn
from transformers import SiglipTextConfig, SiglipTextModel

from aer.language import prompts
from aer.model import Model
from aer.setup_refs import REVISION, SIGLIP

VARIANTS = ("micro", "tiny", "small", "base")


def _count(module: nn.Module, *, trainable: bool = False) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable)


def text_counts() -> dict:
    """Build the pinned text architecture on meta, with no weights, tokenizer or image tower."""
    # The four explicit sizes match the text_config in setup_refs.TEXT_FILES["config.json"].
    cfg = SiglipTextConfig(
        vocab_size=32000, hidden_size=768, intermediate_size=3072, num_attention_heads=12
    )
    with torch.device("meta"):
        tower = SiglipTextModel(cfg).requires_grad_(False)
    vector_bytes = cfg.hidden_size * torch.float32.itemsize
    return {
        "model": f"{SIGLIP}@{REVISION}",
        "frozen": _count(tower),
        "trainable": _count(tower, trainable=True),
        "modules": {k: _count(m) for k, m in tower.text_model.named_children()},
        "cached_prompts": len(prompts()),
        "table_bytes": len(prompts()) * vector_bytes,
        "selected_vector_bytes": vector_bytes,
    }


@torch.no_grad()
def policy_counts(variant: str, mode: str, *, check: bool = False) -> dict:
    """Count actual trainable and deployed parameters, optionally checking CPU forward parity."""
    net = Model(variant, mode).eval()
    train = {k: _count(m, trainable=True) for k, m in net.named_children()}
    total = _count(net)
    if check:
        net.set_text_mean(torch.randn(12, 768))
        inputs = (
            torch.randint(256, (2, 1, 3, 64, 96), dtype=torch.uint8),
            torch.randn(2, 1, 14),
            torch.randn(2, 768),
        )
        controls, stop, _ = net(*inputs)
        if controls.shape != (2, 1, 4) or stop.shape != (2, 1):
            raise RuntimeError("Unexpected policy output shapes")
        if not (torch.isfinite(controls).all() and torch.isfinite(stop).all()):
            raise RuntimeError("Nonfinite policy output")
    net.deploy()
    deployed = {k: _count(m) for k, m in net.named_children()}
    if check:
        if net.dynamics is not None or _count(net, trainable=True):
            raise RuntimeError("Deployment did not strip dynamics or freeze all parameters")
        torch.testing.assert_close(net(*inputs)[:2], (controls, stop), atol=0, rtol=0)
    return {
        "variant": variant,
        "mode": mode,
        "trainable": sum(train.values()),
        "training_only": total - _count(net),
        "deployed": _count(net),
        "modules": {
            k: {"trainable": count, "deployed": deployed.get(k, 0)} for k, count in train.items()
        },
        "checked_forward_parity": check,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=(*VARIANTS, "all"), default="tiny")
    parser.add_argument(
        "--mode", choices=("fork", "fork_bc", "bc", "jepa", "delta"), default="fork"
    )
    parser.add_argument("--check", action="store_true", help="Verify single-frame export parity")
    args = parser.parse_args()
    variants = VARIANTS if args.variant == "all" else (args.variant,)
    torch.set_num_threads(1)
    torch.manual_seed(231)
    policies = [policy_counts(v, args.mode, check=args.check) for v in variants]
    print(json.dumps({"text": text_counts(), "policies": policies}, indent=2))
