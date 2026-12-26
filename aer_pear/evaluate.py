"""Select a run without tuning on evaluation flights, then write one full record per task."""

from __future__ import annotations

import argparse
from pathlib import Path

from aer_pear.loops import Forward, evaluate, rows_for, sha, validation, verify_server


def restore(checkpoint=None, history=1, width=352, reason=None):
    import torch

    from aer_pear.policy import Actor
    from aer_pear.weights import REVISION

    if checkpoint:
        data = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if data["base_revision"] != REVISION:
            raise ValueError("Incorrect base model")
        actor = Actor(**data["policy"])
        actor.load(data["adapter"])
    else:
        actor = Actor(history=history, width=width, reason=reason or 0)
    if reason is not None:
        actor.reason = reason
    return actor


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", type=Path, default=Path("/nav/runs/tasks.json"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--port", type=int, default=8792)
    p.add_argument(
        "--panels", nargs="+", choices=["test", "novel", "val"], default=["novel", "test"]
    )
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--history", type=int, default=1)
    p.add_argument("--width", type=int, default=352)
    p.add_argument("--reason", type=int)
    p.add_argument("--no-guard", action="store_true")
    p.add_argument(
        "--stop-cm",
        type=int,
        choices=(10, 30, 60, 125),
        help="Stop after a translation no longer than this many horizontal cm.",
    )
    p.add_argument(
        "--ablation",
        choices=["none", "no_rgb", "no_text", "no_range", "no_history"],
        default="none",
    )
    p.add_argument(
        "--also",
        nargs="+",
        default=[],
        choices=["base", "no_text", "no_rgb", "no_range", "no_history", "no_guard"],
        help="After the named run, evaluate these controls with the same frozen backbone. Appends -CONTROL to --out and --name.",
    )
    p.add_argument(
        "--also-stop-bias",
        type=float,
        help="Also evaluate a separate run with this constant added to the STOP logit.",
    )
    p.add_argument(
        "--paired-ablations",
        action="store_true",
        help="Run no_text/no_rgb/no_range/no_history/no_guard only on the fixed same-start pairs. The main, base and calibrated runs remain complete.",
    )
    p.add_argument("--val-n", type=int)
    m = p.add_mutually_exclusive_group()
    m.add_argument("--checkpoint", type=Path)
    m.add_argument("--straight", action="store_true")
    a = p.parse_args()
    rows = rows_for(a.tasks)
    if a.val_n is not None:
        if a.panels != ["val"]:
            p.error("--val-n requires --panels val")
        rows = validation(rows, a.val_n)
    if a.also and (a.straight or a.no_guard or a.ablation != "none" or not a.checkpoint):
        p.error("--also needs a checkpoint and an unmodified primary run")
    if len(a.also) != len(set(a.also)) or a.batch < 1:
        p.error("Expected unique controls and a positive batch size")
    if a.stop_cm and (
        a.also_stop_bias
        or a.straight
        or a.no_guard
        or a.ablation != "none"
        or set(a.also) - {"base"}
    ):
        p.error("Test displacement STOP separately, with no other interventions")
    digest = sha(a.tasks)
    verify_server(a.port, digest)
    signature = sha(a.checkpoint) if a.checkpoint else None
    if a.paired_ablations and (
        a.val_n or not a.also or not any(r["split"] in a.panels and r["pair"] for r in rows)
    ):
        p.error("Paired controls require --also and a panel with paired tasks")
    policy = Forward() if a.straight else restore(a.checkpoint, a.history, a.width, a.reason)
    if a.checkpoint:
        import torch

        initial = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
        if initial["tasks_sha256"] != digest:
            raise ValueError("Checkpoint task manifest mismatch")
    if a.also_stop_bias and (a.straight or a.no_guard or a.ablation != "none"):
        p.error("Calibrate the unmodified actor only")
    variants = [None, *a.also]
    if a.also_stop_bias:
        variants.append("calibrated")
    for variant in variants:
        suffix = "-" + variant if variant else ""
        ablation = a.ablation if variant in (None, "base", "no_guard", "calibrated") else variant
        if variant == "base":
            # Keep the exact same architecture, prompt and input history.
            # B=0 makes each low-rank update exactly zero, independently of A.
            policy.load(
                {k: (v * 0 if k.endswith(".b") else v) for k, v in initial["adapter"].items()}
            )
        elif variant and "base" in a.also:
            policy.load(initial["adapter"])
        policy.ablation = ablation
        policy.stop_bias = a.also_stop_bias if variant == "calibrated" else 0.0
        if not a.straight:
            policy.history = 0 if ablation == "no_history" else policy.config["history"]
        guard = not (a.no_guard or variant == "no_guard")
        config = dict(
            **policy.config,
            guard=guard,
            limit=a.limit,
            batch=a.batch,
            ablation=ablation,
            reason_override=a.reason,
            straight=a.straight,
        )
        if policy.stop_bias:
            config["stop_bias"] = policy.stop_bias
        if a.stop_cm:
            policy.stop_cm = config["stop_cm"] = a.stop_cm
        meta = {
            "model": a.name + suffix,
            "tasks_sha256": digest,
            "checkpoint_sha256": None if variant == "base" else signature,
            "config": config,
        }
        for panel in a.panels:
            chosen = [r for r in rows if r["split"] == panel]
            if a.paired_ablations and variant not in (None, "base", "calibrated"):
                chosen = [r for r in chosen if r["pair"]]
                if not chosen:
                    continue
            print(
                meta["model"],
                panel,
                evaluate(
                    policy,
                    chosen,
                    a.port,
                    a.limit,
                    a.batch,
                    out=a.out.with_name(a.out.name + suffix),
                    metadata=meta,
                    guard=guard,
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
