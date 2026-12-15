"""Freeze SigLIP and store one unnormalized text vector per simulation instruction."""

import argparse
from pathlib import Path

import torch
from transformers import SiglipTextModel, SiglipTokenizer

from scale_nav.data import load_episodes, verify_file

MODEL_SHA256 = {
    "model.safetensors": "2c63cb7d1f2e95ba501893cbb8faeb4ea9a3af295498d35097126228659c2af8",
    "config.json": "cd85b3d28829722820bcb89a2cfbb4160e55fd359249a3044da724166a8d9688",
    "spiece.model": "1e5036bed065526c3c212dfbe288752391797c4bb1a284aa18c9a0b23fcaf8ec",
    "special_tokens_map.json": "2b6a1ff67a27e0df9ac0c7d93250fc0d87431c7b366b3d5669217104f9088a26",
    "tokenizer_config.json": "d6423dae508cc3a129d22ea443841c111832a1a73125b8f25ea8736951698bcb",
}


@torch.inference_mode()
def encode(instructions: list[str], path: Path, device: str, batch_size: int):
    for name, digest in MODEL_SHA256.items():
        verify_file(path / name, {"sha256": digest})
    tokenizer = SiglipTokenizer.from_pretrained(path, local_files_only=True)
    model, info = SiglipTextModel.from_pretrained(
        path, use_safetensors=True, local_files_only=True, output_loading_info=True
    )
    if info["missing_keys"] or info["mismatched_keys"]:
        raise ValueError("Incomplete SigLIP text weights")
    model.requires_grad_(False).eval().to(device)
    print("Frozen text parameters", sum(p.numel() for p in model.parameters()), flush=True)
    vectors = {}
    for i in range(0, len(instructions), batch_size):
        batch = instructions[i : i + batch_size]
        # SigLIP pools the final position after fixed-length padding.
        tokens = tokenizer(
            batch, padding="max_length", max_length=64, truncation=True, return_tensors="pt"
        ).to(device)
        pooled = model(**tokens).pooler_output.float().cpu()
        if pooled.shape != (len(batch), 768) or not torch.isfinite(pooled).all():
            raise ValueError("Expected finite 768-dimensional SigLIP embeddings")
        vectors.update(zip(batch, pooled.unbind(0), strict=True))
    return vectors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Pinned ScaleNav checkout")
    parser.add_argument("--model", type=Path, required=True, help="Local siglip-base-patch16-224")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    episodes = load_episodes(args.source, instructions="goto")
    texts = sorted({ep.instruction for ep in episodes})
    vectors = encode(texts, args.model, args.device, args.batch_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_suffix(".partial.pt")
    torch.save(vectors, partial)
    partial.replace(args.output)
    print(f"{len(episodes)} demonstrations, {len(vectors)} unique instructions at {args.output}")


if __name__ == "__main__":
    main()
