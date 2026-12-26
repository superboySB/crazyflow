"""Cloud actor attached to the same simulator and action grammar as evaluation."""

from __future__ import annotations

import argparse
import json
import time
from collections import OrderedDict
from pathlib import Path

from aer_pear.control import should_stop
from aer_pear.evaluate import restore
from aer_pear.loops import sha, verify_server
from aer_pear.rpc import request, serve


class ConsoleActor:
    def __init__(self, actor, model, port, limit, early=(0, 0)):
        self.actor = actor
        self.name = model
        self.early = early
        self.port = port
        self.limit = limit
        self.sessions = OrderedDict()

    def tasks(self):
        return {"tasks": request(self.port, "/tasks"), "model": self.name}

    def reset(self, payload):
        key = payload["id"]
        return self.fly(key, [], {"id": key, "limit": self.limit, "guard": True})

    def step(self, payload):
        sid = payload["session"]
        code = payload["action"]
        if code is not None and (type(code) is not int or not 0 <= code <= 9):
            raise ValueError("Invalid motion")
        key, history = self.sessions[sid]
        ms = probs = None
        override = False
        if code is None:
            start = time.perf_counter()
            codes, prob, _ = self.actor.decide([history])
            ms = (time.perf_counter() - start) * 1000
            code, probs = codes[0], prob[0]
            if code and should_stop(history[-1]["state"], probs[0], *self.early):
                code, override = 0, True
        # Never retry a failed non-idempotent RPC.
        self.sessions.pop(sid)
        result = self.fly(key, history, {"sid": sid, "code": code}, probs, ms)
        if override:
            result["reason"] = "early_stop"
        return result

    def fly(self, key, history, item, probs=None, ms=None):
        (row,) = request(self.port, "/batch", {"items": [item], "gui": True})
        sid = row["sid"]
        if not row["done"]:
            history.append({k: row[k] for k in ("instruction", "image", "state")})
            self.sessions[sid] = (key, history[-self.actor.history - 1 :])
            while len(self.sessions) > 32:
                self.sessions.popitem(last=False)
        return dict(
            session=sid,
            id=key,
            model=self.name,
            action=item.get("code"),
            state=row["instruments"],
            samples=row["samples"],
            probs=probs,
            latency_ms=ms,
            reason=row.get("reason", ""),
            success=bool(row.get("metrics", {}).get("success")),
            **{
                k: row[k]
                for k in (
                    "instruction",
                    "image",
                    "done",
                    "step",
                    "turn",
                    "tof",
                    "trace",
                    "path",
                    "t",
                )
            },
        )

    def run(self, port):
        serve(
            port,
            {
                ("GET", "/tasks"): self.tasks,
                ("POST", "/reset"): self.reset,
                ("POST", "/step"): self.step,
            },
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8791)
    p.add_argument("--sim", type=int, default=8792)
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--checkpoint", type=Path)
    rule = p.add_mutually_exclusive_group()
    rule.add_argument("--stop-bias", type=float, default=0.0)
    rule.add_argument("--early", type=Path, help="Validation selection from aer_pear.stall")
    rule.add_argument(
        "--stop-cm",
        type=int,
        choices=(10, 30, 60, 125),
        help="Fixed early STOP without a probability gate",
    )
    a = p.parse_args()
    early = (a.stop_cm or 0, 0)
    if a.early:
        if not a.checkpoint:
            p.error("--early requires --checkpoint")
        spec = json.loads(a.early.read_bytes())
        matches = [
            k for k, v in spec["runs"].items() if v["checkpoint_sha256"] == sha(a.checkpoint)
        ]
        if len(matches) != 1 or "validation" not in spec:
            p.error("Wrong early STOP selection for this adapter")
        early = tuple(spec["chosen"][matches[0]])
    actor = restore(a.checkpoint)
    title = "Qwen3.8-27B"
    if a.checkpoint:
        import torch

        ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
        verify_server(a.sim, ckpt["tasks_sha256"])
        title += f" · {ckpt['method'].upper()} / {ckpt['step']}"
    if a.stop_bias:
        actor.stop_bias = a.stop_bias
        title += f" · STOP {a.stop_bias:+g}"
    if early[0]:
        title += f" · ≤{early[0]} cm"
    ConsoleActor(actor, title, a.sim, a.limit, early).run(a.port)


if __name__ == "__main__":
    main()
