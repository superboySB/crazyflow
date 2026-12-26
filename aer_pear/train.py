"""Online PEAR updates and a separate, same-backbone behavior cloning control."""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from aer_pear.learning import advantages, outcome
from aer_pear.loops import evaluate, rollout, rows_for, sha, summary, validation, verify_server
from aer_pear.policy import Actor
from aer_pear.protocol import action
from aer_pear.weights import REVISION


def bc_data(root, task_hash, rows):
    info = json.loads((root.parent / "expert-summary.json").read_bytes())
    if info["tasks_sha256"] != task_hash:
        raise ValueError("Teacher task mismatch")
    train = {r["id"]: r["instruction"] for r in rows if r["split"] == "train"}
    items = []
    seen = set()
    for path in sorted(root.glob("*.json")):
        row = json.loads(path.read_bytes())
        key = row["id"]
        if key not in train or key in seen or path.stem != key:
            raise ValueError(path)
        seen.add(key)
        seq = row["observations"]
        if not row["actions"] or row["actions"][-1] != 0:
            raise ValueError("Unfinished expert")
        for i, (frame, code) in enumerate(zip(seq, row["actions"], strict=True)):
            if frame["instruction"] != train[key]:
                raise ValueError("Unexpected prompt")
            action(code)
            previous = frame["state"]["flight"]["move"]
            if type(previous) is not int or previous != (row["actions"][i - 1] if i else 0):
                raise ValueError("Incorrect previous action")
            if code == 0 and i + 1 < len(seq):
                raise ValueError("Early STOP")
            items.append((seq[: i + 1], code))
    if len(seen) != info["success"]:
        raise ValueError("Missing BC examples")
    return items


def update_bc(policy, examples, rng, a):
    batch = rng.sample(examples, a.bc_batch)
    loss, accuracy = 0.0, 0.0
    for i in range(0, len(batch), a.batch):
        part = batch[i : i + a.batch]
        images, codes = zip(*part, strict=True)
        nll, acc = policy.imitate(images, codes)
        weight = len(part) / len(batch)
        (nll * weight).backward()
        loss += nll.item() * weight
        accuracy += acc.item() * weight
    return {"loss": loss, "accuracy": accuracy, "tokens": len(batch)}


class NoRewardSpread(RuntimeError):
    def __init__(self, trials):
        super().__init__(
            "No reward spread. Inspect training distribution and sampling temperature."
        )
        self.trials = trials


def update_grpo(policy, train, rng, a, step):
    """One optimizer step per accepted batch. All samples use pre-update probabilities."""
    examples = []
    events = []
    tokens = 0
    filtered = 0
    accepted = []
    candidates = train
    if step <= a.easy_steps:
        candidates = [r for r in train if r["geodesic_m"] < 3.8 and not r["strict"]]
    if not candidates:
        raise ValueError("Empty curriculum")
    trials = []
    distribution = []
    while len(accepted) < a.groups:
        if filtered >= a.resample_limit:
            raise NoRewardSpread(trials)
        task = rng.choice(candidates)
        obs, turns, starts, tapes = rollout(
            policy, [task] * a.draws, a.port, a.limit, record=True, batch=a.batch, temp=a.temp
        )
        if len(set(starts)) != 1:
            raise ValueError("Mismatched group reset")
        scores = [outcome(task, x, a.reward) for x in obs]
        values = torch.tensor([scores], dtype=torch.float32, device=policy.device)
        adv, keep = advantages(values)
        events.extend(obs)
        distribution.extend(d["probs"] for row in turns for d in row)
        trials.append(
            {
                "id": task["id"],
                "rewards": scores,
                "successes": [int(o["metrics"]["success"]) for o in obs],
                "reasons": [o["reason"] for o in obs],
                "accepted": bool(keep.item()),
                "actions": [[d["code"] for d in row] for row in turns],
            }
        )
        if not keep.item():
            filtered += 1
            del tapes
            continue
        accepted.append(scores)
        for ids, tape in tapes:
            examples.append((tape, adv[0, ids]))
            tokens += tape.tokens()
    drift = loss = reference_kl = 0.0
    for tape, adv in examples:
        value, diff, kl = policy.loss(tape, adv, a.temp, a.anchor)
        if a.anchor:
            reference_kl += kl.item() / tokens
        (value / tokens).backward()
        loss += value.item() / tokens
        drift = max(drift, diff.item())
    metric = summary(events)
    if a.anchor:
        metric["reference_kl"] = reference_kl
    if distribution:
        probs = np.asarray(distribution)
        metric["motion_entropy"] = float(-(probs * np.log(np.maximum(probs, 1e-30))).sum(1).mean())
        metric["mean_stop_prob"] = float(probs[:, 0].mean())
        metric["mean_turns"] = len(distribution) / len(events)
    return dict(
        loss=loss,
        tokens=tokens,
        filtered=filtered,
        policy_drift=drift,
        reward=float(np.mean(accepted)),
        episodes=len(events),
        **metric,
    ), trials


def save(target, payload):
    tmp = target.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(target)


def run(a, policy=None):
    if a.out.exists() and any(a.out.iterdir()):
        raise ValueError("Training outputs already exist. Choose a fresh --out.")
    a.out.mkdir(parents=True, exist_ok=True)
    args = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}
    rows = rows_for(a.tasks)
    task_hash = sha(a.tasks)
    train = [x for x in rows if x["split"] == "train"]
    check = validation(rows, a.val_n)
    if not train or not check:
        raise ValueError("Expected training and validation tasks")
    bc = a.method == "bc"
    rng = random.Random(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    if policy is None:
        verify_server(a.port, task_hash)
        policy = Actor(rank=a.rank, last=a.last, history=a.history, width=a.width, reason=a.reason)
    if a.start:
        initial = torch.load(a.start, map_location="cpu", weights_only=True)
        if initial["base_revision"] != REVISION or initial["tasks_sha256"] != task_hash:
            raise ValueError("Incompatible initial policy")
        if initial["method"] != a.method:
            raise ValueError("Cannot mix PEAR and BC")
        policy.load(initial["adapter"])
    if bc:
        train = bc_data(a.expert, task_hash, rows)
    info = {
        "args": args,
        "method": a.method,
        "tasks_sha256": task_hash,
        "base_revision": REVISION,
        "init_sha256": sha(a.start) if a.start else None,
        "validation_ids": [r["id"] for r in check],
        "counts": policy.counts,
        "policy": policy.config,
    }
    (a.out / "config.json").write_text(json.dumps(info, indent=2))
    opt = torch.optim.AdamW(
        list(policy.trainable.values()), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01
    )
    writer = SummaryWriter(str(a.out / "tensorboard"), flush_secs=10)
    best = (-1, -1)
    totals = Counter()
    clock = time.monotonic()
    with (a.out / "events.jsonl").open("w") as f:

        def emit(tag, step, stats, **details):
            event = dict(
                step=step, tag=tag, elapsed_s=time.monotonic() - clock, metrics=stats, **details
            )
            print(
                tag,
                step,
                round(event["elapsed_s"], 2),
                {k: round(v, 5) for k, v in stats.items()},
                flush=True,
            )
            print(json.dumps(event, allow_nan=False), file=f, flush=True)
            for key, value in stats.items():
                writer.add_scalar(tag + "/" + key, value, step)
            writer.flush()

        for step in range(a.steps + 1):
            if step:
                start = time.monotonic()
                opt.zero_grad(set_to_none=True)
                if bc:
                    stats = update_bc(policy, train, rng, a)
                    details = {}
                else:
                    try:
                        stats, trials = update_grpo(policy, train, rng, a, step)
                    except NoRewardSpread as failure:
                        # No gradients or synthetic validation points for rejected samples.
                        stopped = {
                            "last_update": step - 1,
                            "reason": str(failure),
                            "trials": failure.trials,
                        }
                        (a.out / "stopped.json").write_text(
                            json.dumps(stopped, allow_nan=False) + "\n"
                        )
                        writer.close()
                        print("early stop", step - 1, str(failure), flush=True)
                        return
                    details = {"trials": trials}
                    totals["flights"] += stats["episodes"]
                norm = torch.nn.utils.clip_grad_norm_(
                    list(policy.trainable.values()), 1.0, error_if_nonfinite=True
                )
                opt.step()
                totals["decisions_and_tokens"] += stats["tokens"]
                stats.update(
                    duration_s=time.monotonic() - start,
                    grad_norm=norm.item(),
                    allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                )
                emit("train", step, stats, **details)
            if step == a.steps or step % a.validate_every == 0:
                result = evaluate(policy, check, a.port, a.limit, a.batch)
                emit("validation", step, result)
                rank = (result["success"], result["spl"])
                data = dict(**info, step=step, metrics=result, adapter=policy.state())
                if rank > best:
                    best = rank
                    save(a.out / "best.pt", data)
                save(a.out / f"step-{step:04d}.pt", data)
            if step:
                save(a.out / "latest.pt", dict(**info, step=step, adapter=policy.state()))
    writer.close()
    print("complete", dict(totals), best, flush=True)


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", type=Path, default=Path("/nav/runs/tasks.json"))
    p.add_argument("--expert", type=Path, default=Path("/nav/runs/expert"))
    p.add_argument("--method", choices=["pear", "bc"], required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--start", type=Path, help="Warm-start adapters from the same method. Restarts AdamW."
    )
    p.add_argument("--port", type=int, default=8792)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--last", type=int, default=8)
    p.add_argument("--history", type=int, default=1)
    p.add_argument("--width", type=int, default=352)
    p.add_argument(
        "--reason",
        type=int,
        default=0,
        help="Maximum sampled language tokens before constrained JSON",
    )
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--groups", type=int, default=1)
    p.add_argument("--draws", type=int, default=6)
    p.add_argument("--bc-batch", type=int, default=16)
    p.add_argument("--temp", type=float, default=1.0)
    p.add_argument(
        "--anchor",
        type=float,
        default=0.0,
        help="Auxiliary forward KL from the unadapted motion distribution, direct PEAR only",
    )
    p.add_argument("--reward", choices=["binary", "progress"], default="progress")
    p.add_argument("--resample-limit", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--easy-steps", type=int, default=0)
    p.add_argument("--validate-every", type=int, default=16)
    p.add_argument("--val-n", type=int, default=24)
    a = p.parse_args()
    if a.anchor < 0 or (a.anchor and (a.method != "pear" or a.reason)):
        p.error("The optional distribution anchor requires direct PEAR with --reason 0")
    if a.method == "bc" and a.reason:
        p.error("BC targets motion only")
    if (
        a.draws < 2
        or a.temp <= 0
        or min(a.groups, a.batch, a.bc_batch, a.steps, a.val_n, a.validate_every) < 1
    ):
        p.error("Invalid sampling or evaluation budget")
    return a


if __name__ == "__main__":
    run(options())
