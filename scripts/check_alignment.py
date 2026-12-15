"""One action-alignment gradient check from the released policy, not a P1 restart."""

import argparse
import json
from pathlib import Path

import torch
from accelerate.utils import send_to_device, set_seed
from awm.training.data import build_sources, collate_samples
from awm.training.objective import FlowObjective, set_trainable
from awm.training.recipe import load_recipe
from awm.training.runner import encode_text, load_model, load_text_encoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "checkpoint",
        "base-model",
        "video-cache",
        "action-cache",
        "action-meta",
        "action-split",
        "output",
    ):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    Path(args.output).parent.mkdir(exist_ok=True, parents=True)
    set_seed(42)
    recipe = load_recipe("align")
    recipe["text_dropout"] = 0.0
    sources, fingerprints = build_sources(args, recipe)
    idx = 1
    batch = collate_samples([sources[1, idx, 42]])
    if not batch["text"][0].strip() or not batch["past_chunk_mask"].any():
        raise ValueError("Expected language and observed history in action chunk")
    sample, chunk_id = sources.sources[1]._sample_and_current_index(idx)
    if not batch["has_traj"].all() or not batch["trajectory_loss_mask"].any():
        raise ValueError("Expected action-labelled chunk")
    tokenizer, encoder = load_text_encoder(args.base_model, "cuda")
    contexts = encode_text(batch.pop("text"), tokenizer, encoder, "cuda")
    del tokenizer, encoder
    torch.cuda.empty_cache()
    model = load_model(args.base_model, recipe, args.checkpoint).cuda().train()
    model.enable_gradient_checkpointing()
    params = set_trainable(model, recipe["phase"])
    objective = FlowObjective(model, recipe)
    optimizer = torch.optim.AdamW(
        params,
        lr=recipe["learning_rate"],
        betas=recipe["adam_betas"],
        weight_decay=recipe["weight_decay"],
        eps=recipe["adam_epsilon"],
    )
    batch = send_to_device(batch, torch.device("cuda"))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss, metrics = objective(batch, contexts)
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite loss")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(params, recipe["max_grad_norm"], error_if_nonfinite=True)
    head = next(model.dit_model.traj_head.parameters())
    before = head.detach().clone()
    if head.grad is None or head.grad.norm() <= 0:
        raise RuntimeError("No action head gradient")
    optimizer.step()
    change = float((head.detach() - before).abs().max())
    if not 0 < change < float("inf"):
        raise RuntimeError("No finite head update")
    report = {
        "purpose": "single supervised action-alignment step from published weights",
        "samples": 1,
        "text_dropout": 0.0,
        "episode": sample["key"],
        "chunk_id": chunk_id,
        "seed": 42,
        "optimizer": "AdamW",
        "trainable": sum(p.numel() for p in params),
        "grad_norm": float(norm),
        "max_head_change": change,
        "loss": loss.item(),
        **{k: v.item() for k, v in metrics.items()},
        "peak_memory_gib": torch.cuda.max_memory_allocated() / 2**30,
        "data_sha256": {
            Path(k).name + ":" + Path(k).parent.name: v for k, v in fingerprints.items()
        },
    }
    print(json.dumps(report, indent=2))
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
