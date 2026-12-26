"""Compare trained adapters on validation only, before running the two held-out panels."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch

from aer_pear.loops import evaluate, rows_for, sha, validation, verify_server
from aer_pear.policy import Actor
from aer_pear.weights import REVISION


def candidates(paths, digest):
    labels = set()
    method = None
    for path in paths:
        key = f"{path.parent.name}-{path.stem}"
        data = torch.load(path, map_location="cpu", weights_only=True)
        if method is None:
            method = data["method"]
        if data["base_revision"] != REVISION or data["tasks_sha256"] != digest:
            raise ValueError(f"Training provenance mismatch in {path}")
        if data["step"] < 1 or data["method"] != method or key in labels:
            raise ValueError("Compare distinct, trained candidates of one method at a time")
        labels.add(key)
        yield key, path, data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", type=Path, default=Path("/nav/runs/tasks.json"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--candidates", type=Path, nargs="+", required=True)
    p.add_argument(
        "--calibrate",
        action="store_true",
        help="After adapter selection, compare STOP biases 0, -1 and +1 on the same validation IDs.",
    )
    p.add_argument("--val-n", type=int, default=96)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--port", type=int, default=8792)
    a = p.parse_args()
    rows = validation(rows_for(a.tasks), a.val_n)
    if len(rows) != a.val_n or a.val_n < 1 or a.batch < 1:
        p.error("Invalid validation or batch count")
    digest = sha(a.tasks)
    verify_server(a.port, digest)
    actor = None
    metrics = {}
    manifest = {
        "tasks_sha256": digest,
        "validation_ids": [r["id"] for r in rows],
        "candidates": metrics,
    }
    paths = {}
    for key, path, data in candidates(a.candidates, digest):
        if actor is None:
            actor = Actor(**data["policy"])
        if actor.config != data["policy"]:
            raise ValueError("Expected the same actor settings for each checkpoint")
        actor.load(data["adapter"])
        info = {
            "model": key,
            "checkpoint_sha256": sha(path),
            "tasks_sha256": digest,
            "config": dict(
                **actor.config,
                guard=True,
                limit=10,
                batch=a.batch,
                ablation="none",
                reason_override=None,
                straight=False,
            ),
        }
        print("validating", key, flush=True)
        scores = evaluate(actor, rows, a.port, 10, a.batch, out=a.out / key, metadata=info)
        paths[key] = path
        metrics[key] = {"scores": scores, "step": data["step"], "sha256": info["checkpoint_sha256"]}

    def rank(k):
        m = metrics[k]["scores"]
        return m["success"], m["spl"]

    winner = max(metrics, key=rank)
    target = a.out / "best.pt"
    shutil.copyfile(paths[winner], target)
    if sha(target) != metrics[winner]["sha256"]:
        raise ValueError("Checkpoint changed during selection")
    manifest["winner"] = winner
    if a.calibrate:
        actor.load(torch.load(target, map_location="cpu", weights_only=True)["adapter"])
        calibration = {"0": metrics[winner]["scores"]}
        for bias in (-1, 1):
            actor.stop_bias = float(bias)
            tag = f"{winner}-stop{bias:+d}"
            meta = {
                "model": tag,
                "tasks_sha256": digest,
                "checkpoint_sha256": metrics[winner]["sha256"],
                "config": dict(**info["config"], stop_bias=float(bias)),
            }
            print("validating", tag, flush=True)
            calibration[str(bias)] = evaluate(
                actor, rows, a.port, 10, a.batch, out=a.out / tag, metadata=meta
            )
        manifest["calibration"] = calibration
        manifest["stop_bias"] = int(
            max(calibration, key=lambda k: (calibration[k]["success"], calibration[k]["spl"]))
        )
    (a.out / "selection.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(winner, metrics[winner], flush=True)


if __name__ == "__main__":
    main()
