"""Cache frozen SigLIP and Wan UMT5 features under the released instruction strings."""

import argparse
import gzip
import json
from pathlib import Path

import torch

from scale_nav.data import _annotations, _manifest, load_benchmark, load_episodes, verify_file
from scripts.cache_language import encode as encode_siglip
from scripts.download_teacher import WAN_SHA256

COUNTS = {"simulation": 2600, "benchmark": 157, "internet": 18249}


def instructions(source, collection):
    if collection == "simulation":
        rows = [ep.instruction for ep in load_episodes(source, instructions="goto")]
    elif collection == "benchmark":
        rows = [ep["instruction"] for ep in load_benchmark(source, "habitatgs_ln")["episodes"]]
    elif collection == "internet":
        folder = _annotations(source)
        _manifest(folder, "internet.jsonl.gz")
        with gzip.open(folder / "internet.jsonl.gz") as stream:
            rows = [json.loads(line)["instructions"]["goto"] for line in stream]
    else:
        raise ValueError(f"Unknown collection {collection}")
    if len(rows) != COUNTS[collection] or not all(isinstance(s, str) and s.strip() for s in rows):
        raise ValueError(f"Missing instructions in {collection}")
    return sorted(set(rows))


def load_umt5(path, device):
    from awm.training.runner import load_text_encoder

    for name, digest in WAN_SHA256.items():
        if "umt5" in name:
            verify_file(path / name, {"sha256": digest})
    tokenizer, model = load_text_encoder(path, device)
    model.requires_grad_(False).eval()
    if tokenizer.padding_side != "right" or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Expected right-padded tokens and a frozen encoder")
    return tokenizer, model


@torch.inference_mode()
def encode_umt5(texts, tokenizer, model, batch_size, keep_tokens):
    vectors, sequences = {}, {}
    device = next(model.parameters()).device
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        tokens = tokenizer(
            batch,
            padding="longest",
            max_length=512,
            truncation=True,
            add_special_tokens=True,
            return_tensors="pt",
        ).to(device)
        valid = tokens.attention_mask.bool()
        length = valid.sum(1)
        last = tokens.input_ids.gather(1, length[:, None] - 1)
        if (last != tokenizer.eos_token_id).any():
            raise ValueError("Expected EOS at the last valid token")
        h = model(tokens.input_ids, attention_mask=tokens.attention_mask)[0]
        pooled = h.float().masked_fill(~valid[..., None], 0).sum(1) / length[:, None]
        if pooled.shape != (len(batch), 4096) or not torch.isfinite(pooled).all():
            raise ValueError("Expected finite UMT5 vectors of length 4096")
        vectors.update(zip(batch, pooled.cpu().unbind(), strict=True))
        if keep_tokens:
            for key, row, n in zip(batch, h.cpu(), length.tolist(), strict=True):
                sequences[key] = row[:n].clone()
    return vectors, sequences


def save(features, path):
    temp = path.with_suffix(".partial.pt")
    torch.save(features, temp)
    temp.replace(path)
    print(f"{path}  {len(features)} unique strings", flush=True)


def cache(args):
    args.output.mkdir(parents=True, exist_ok=True)
    encoder = None
    for name in args.collections:
        texts = instructions(args.source, name)
        print(f"{name}  {COUNTS[name]} annotations", flush=True)
        if "siglip" in args.models:
            siglip = args.weights / "siglip-base-patch16-224"
            vectors = encode_siglip(texts, siglip, args.device, args.batch_size)
            save(vectors, args.output / f"{name}-siglip.pt")
        if "umt5" in args.models:
            if encoder is None:
                encoder = load_umt5(args.weights / "Wan2.2-TI2V-5B", args.device)
            vectors, sequences = encode_umt5(
                texts, *encoder, args.batch_size, args.keep_tokens and name != "internet"
            )
            save(vectors, args.output / f"{name}-umt5.pt")
            if sequences:
                save(sequences, args.output / f"{name}-umt5-tokens.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Pinned ScaleNav checkout")
    parser.add_argument("--weights", type=Path, required=True, help="Parent of both model folders")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--collections", nargs="+", choices=COUNTS, default=list(COUNTS))
    parser.add_argument(
        "--models", nargs="+", choices=("siglip", "umt5"), default=["siglip", "umt5"]
    )
    parser.add_argument(
        "--keep-tokens", action="store_true", help="Keep simulation and benchmark UMT5 tokens"
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    cache(args)
