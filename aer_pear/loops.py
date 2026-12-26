"""Batched on-policy interaction and paired evaluation. The controller never sees task metadata."""

from __future__ import annotations

import base64
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import ClassVar

import numpy as np

from aer_pear.control import should_stop
from aer_pear.rpc import request


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_server(port, digest):
    if request(port, "/manifest")["tasks_sha256"] != digest:
        raise ValueError(
            "Task manifest differs from the running simulator. Check --tasks and restart it."
        )


def rows_for(path):
    rows = json.loads(path.read_bytes())
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate task id")
    owners = {}
    for r in rows:
        if owners.setdefault(r["scene_id"], r["split"]) != r["split"]:
            raise ValueError("Room leakage")
    return rows


def validation(rows, n):
    """Fixed round-robin by room on a seeded ordering. No per-model changes."""
    bins = defaultdict(list)
    for r in rows:
        if r["split"] == "val":
            bins[r["scene_id"]].append(r)
    for group in bins.values():
        group.sort(key=lambda r: hashlib.sha256(("val-2026/" + r["id"]).encode()).digest())
    ordered = []
    for i in range(max(map(len, bins.values()))):
        ordered.extend(bins[k][i] for k in sorted(bins) if i < len(bins[k]))
    return ordered[:n]


def chunks(items, n):
    for i in range(0, len(items), n):
        yield items[i : i + n]


class Forward:
    """No target, pixels, or text. Brake when a frontal ray closes or after three advances."""

    config: ClassVar = {}
    ablation = "none"

    @staticmethod
    def decide(histories, **kwargs):
        codes = []
        for history in histories:
            front = history[-1]["state"]["clearance_cm"]["front"]
            codes.append(0 if len(history) >= 4 or front < 38 else 4)
        return codes, [np.eye(10)[i].tolist() for i in codes], None


def rollout(policy, rows, port, limit, record=False, guard=True, batch=8, temp=1.0, log=False):
    """Only the instruction, physical sensor measurements and RGB are passed to the actor."""
    stop_cm = getattr(policy, "stop_cm", 0)
    if record and stop_cm:
        raise ValueError("Early STOP is evaluation only")
    obs = request(
        port,
        "/batch",
        {"items": [{"id": row["id"], "limit": limit, "guard": guard} for row in rows]},
    )
    history = [[] for _ in rows]
    turns = [[] for _ in rows]
    starts = [hashlib.sha256(base64.b64decode(x["image"])).hexdigest() for x in obs]
    frames = []
    while True:
        active = [i for i, o in enumerate(obs) if not o["done"]]
        if not active:
            break
        actions = []
        for i in active:
            if obs[i]["instruction"] != rows[i]["instruction"]:
                raise ValueError("Prompt mismatch")
            history[i].append({k: obs[i][k] for k in ("instruction", "image", "state")})
        for ids in chunks(active, batch):
            start = time.perf_counter()
            codes, probs, tape = policy.decide(
                [history[i] for i in ids], sample=record, record=record, temp=temp
            )
            ms = 1000 * (time.perf_counter() - start)
            if record:
                frames.append((ids, tape))
            for i, code, p in zip(ids, codes, probs, strict=True):
                # Preserve the raw model probabilities even on a rule-triggered stop.
                selected = code
                if stop_cm and should_stop(history[i][-1]["state"], p[0], stop_cm, 0):
                    code = 0
                actions.append({"sid": obs[i]["sid"], "code": code})
                turns[i].append(
                    {
                        "code": code,
                        **({"selected": selected} if stop_cm else {}),
                        "start": obs[i]["step"],
                        "stop_prob": p[0],
                        "probs": p,
                        "latency_ms": ms,
                        "batch": len(ids),
                    }
                )
        if any(len(turns[i]) > limit for i in active):
            raise ValueError("Turn limit ignored")
        result = request(port, "/batch", {"items": actions, "log": log})
        for i, o in zip(active, result, strict=True):
            if o["sid"] != obs[i]["sid"]:
                raise ValueError("Session mismatch")
            obs[i] = o
    return obs, turns, starts, frames


def summary(results):
    count = len(results)
    if not count:
        raise ValueError("No evaluation data")
    return {
        "count": count,
        "success": sum(int(x["metrics"]["success"]) for x in results) / count,
        "spl": sum(float(x["metrics"]["spl"]) for x in results) / count,
        "collisions": sum(x["reason"] == "collision" for x in results) / count,
        "false_stop": sum(
            x["reason"] == "model_stop" and not x["metrics"]["success"] for x in results
        )
        / count,
        "timeout": sum(x["reason"] in {"max_steps", "turn_limit"} for x in results) / count,
    }


def evaluate(policy, rows, port, limit, batch, *, out=None, metadata=None, guard=True):
    # Keep each scene resident while its entire panel is played.
    rooms = defaultdict(list)
    for row in rows:
        rooms[row["scene_id"]].append(row)
    results = []
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
    for scene in sorted(rooms):
        todo = []
        for row in rooms[scene]:
            target = out / (row["id"] + ".json") if out else None
            if target and target.exists():
                saved = json.loads(target.read_bytes())
                if any(saved[k] != v for k, v in metadata.items()) or saved["id"] != row["id"]:
                    raise ValueError(f"Would mix runs at {target}")
                f = saved["flight"]
                results.append({"metrics": f["metrics"], "reason": f["termination"]})
            else:
                todo.append(row)
        for group in chunks(todo, batch):
            obs, turns, starts, _ = rollout(
                policy, group, port, limit, guard=guard, batch=batch, log=out is not None
            )
            results.extend(obs)
            if out is None:
                continue
            for row, o, track, first in zip(group, obs, turns, starts, strict=True):
                dst = out / (row["id"] + ".json")
                values = dict(
                    id=row["id"], initial_sha256=first, turns=track, flight=o["flight"], **metadata
                )
                tmp = dst.with_suffix(".tmp")
                tmp.write_text(json.dumps(values, allow_nan=False, separators=(",", ":")))
                tmp.replace(dst)
        if out is not None:
            print(scene, len(results), "/", len(rows), summary(results), flush=True)
    return summary(results)
