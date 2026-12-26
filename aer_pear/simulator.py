"""Run one shared Crazyflow simulator process for a batch of PEAR episodes."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import secrets
from collections import OrderedDict
from pathlib import Path

from PIL import Image

from aer_pear.control import ranges
from aer_pear.env import FlightEnv, World, instruments
from aer_pear.protocol import action
from aer_pear.rpc import serve


def encode(image, quality=95):
    f = io.BytesIO()
    image.save(f, format="JPEG", quality=quality, subsampling=0 if quality == 95 else 2)
    return base64.b64encode(f.getvalue()).decode()


def readout(trace):
    return {
        "rpy": trace[4:7],
        "vel": trace[11:14],
        "pos": trace[8:11],
        "rates": trace[14:17],
        "cmd": trace[:4],
        "rpm": trace[17:21],
        "thrust": trace[7],
    }


def dashboard(env, start):
    """Re-integrate only for display, with no extra observation available to the actor."""
    from scale_nav.geometry import benchmark_camera

    state = instruments(env.data)
    samples = []
    if start < len(env.commands):
        fps = 16
        poses, times, lengths, states = contact_replay().trace(env.log(), env.mesh, fps)
        if env.reason == "collision":
            state = readout(states[-1])
        camera = env.world.camera(env.scene)
        for k in range(start * fps // 4, len(times) - 1):
            pose = poses[k]
            world = pose.copy()
            world[2] += env.mesh.floor_y
            origin, axes = benchmark_camera(
                world,
                env.task["cam_pitch_deg"],
                env.task["cam_forward_m"],
                env.task["start_quat_wxyz"] if not k else None,
            )
            image = Image.fromarray(camera.rgb(origin, axes, env.task["hfov_deg"]))
            index = k * 4 // fps
            samples.append(
                {
                    "t": float(times[k]),
                    "step": index + 1,
                    "path": float(lengths[k]),
                    "trace": [p[:2] for p in env.poses[: index + 1]] + [pose[:2].tolist()],
                    "tof": ranges(env.sensor.sense(pose)).tolist(),
                    "image": encode(image, 83),
                    "state": readout(states[k]),
                }
            )
    return {
        "instruments": state,
        "samples": samples,
        "tof": ranges(env.sensor.sense(env.pose)).tolist(),
        "trace": [p[:2] for p in env.poses],
        "path": env.length,
        "t": env.elapsed,
    }


def contact_replay():
    from aer_pear.telemetry import Replay
    from scale_nav.flight import Flight

    if not hasattr(contact_replay, "processor"):
        contact_replay.processor = Replay(Flight("cpu"))
    return contact_replay.processor


class Sessions:
    def __init__(self, rows, cache):
        self.world = World(camera_cache=cache)
        self.rows = {r["id"]: r for r in rows}
        if len(self.rows) != len(rows):
            raise ValueError("Repeated key")
        self.active = OrderedDict()

    def tasks(self):
        return [
            {k: r[k] for k in ("id", "scene_id", "instruction", "blocked", "split")}
            for r in self.rows.values()
        ]

    def batch(self, payload):
        """Never send metrics mid-flight. BC supervision is generated offline."""
        items = payload["items"]
        if not 0 < len(items) <= 128:
            raise ValueError("Invalid batch size")
        gui = payload.get("gui", False)
        results = []
        for item in items:
            if "id" in item:
                sid = secrets.token_hex(16)
                limit = item.get("limit", 10)
                if type(limit) is not int or not 1 <= limit <= 20:
                    raise ValueError("Invalid turn budget")
                env = FlightEnv(
                    self.rows[item["id"]], self.world, turns=limit, guard=item.get("guard", True)
                )
                start = 0
                obs = env.open()
            else:
                sid = item["sid"]
                env = self.active.pop(sid)
                start = len(env.commands)
                obs = env.step(action(item["code"]))
            out = {
                "sid": sid,
                "instruction": obs["instruction"],
                "state": obs["state"],
                "done": obs["done"],
                "step": len(env.commands),
                "turn": env.episode.num_chunks,
            }
            if not obs["done"]:
                self.active[sid] = env
                while len(self.active) > 256:
                    self.active.popitem(last=False)[1].close()
                out["image"] = encode(obs["images"][0])
            else:
                out.update(reward=sum(obs["rewards"]), reason=env.reason, metrics=env.metrics)
                if payload.get("log"):
                    out["flight"] = env.log()
                if gui:
                    out["image"] = encode(env.render())
            if gui:
                out.update(dashboard(env, start))
            results.append(out)
        return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", type=Path, default=Path("/nav/runs/tasks.json"))
    p.add_argument("--port", type=int, default=8792)
    p.add_argument("--cache", type=int, default=3)
    args = p.parse_args()
    payload = args.tasks.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    table = Sessions(json.loads(payload), args.cache)
    serve(
        args.port,
        {
            ("GET", "/tasks"): table.tasks,
            ("POST", "/batch"): table.batch,
            ("GET", "/manifest"): lambda: {"tasks_sha256": digest},
        },
    )


if __name__ == "__main__":
    main()
