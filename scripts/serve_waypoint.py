"""Serve a common visual waypoint model and alternative local trackers over loopback."""

import argparse
import base64
import json
import random
import re
import threading
from collections import OrderedDict
from contextlib import ExitStack, contextmanager
from http.server import HTTPServer
from pathlib import Path

import numpy as np
import torch

from scale_nav.full_dataset import digest, gather_text, load_dict
from scale_nav.student_client import RGB_SHAPE
from scale_nav.waypoint import directional_hint, make_waypoint
from scripts.serve_full import Policy, text_table
from scripts.serve_student import handler

RGB_BYTES = int(np.prod(RGB_SHAPE))
TOF_BYTES = 4 * 8 * 8 * 4


def shuffle_text(keys):
    order = sorted(keys)
    if len(order) < 2:
        raise ValueError("Shuffling needs multiple instructions")
    random.Random(231).shuffle(order)
    return dict(zip(order, order[1:] + order[:1], strict=True))


def update_waypoint(old, odometry, observation):
    """Shift the previous endpoint by measured body motion, then correct with current RGB."""
    if old is None:
        return observation.copy()
    x, y = old - odometry[:2]
    c, s = np.cos(odometry[2]), np.sin(odometry[2])
    propagated = np.array([x * c + y * s, -x * s + y * c])
    return 0.92 * propagated + 0.08 * observation


def track(point):
    """Obstacle-blind waypoint tracking at 4 Hz, with clockwise-positive yaw."""
    x, y = point
    angle = np.arctan2(y, max(x, 0.02))
    speed = min(0.14, 0.30 * np.linalg.norm(point))
    return np.array(
        [
            speed * max(0, np.cos(angle)),
            np.clip(0.55 * speed * np.sin(angle), -0.05, 0.05),
            np.clip(0.58 * angle, -0.23, 0.23),
        ]
    )


class Inference(Policy):
    """One serialized inference worker per seed. GPU buffers shared between variants."""

    @torch.inference_mode()
    def __init__(self, vision, checkpoint, cache, device, graph):
        self.vision = vision
        self.model = make_waypoint(checkpoint["seed"])
        self.model.load_state_dict(checkpoint["model"])
        self.model.requires_grad_(False).eval().to(device)
        self.text = text_table(cache, checkpoint["text_fit"], "umt5", device)
        self.hints = {k: torch.tensor([directional_hint(k)], device=device) for k in self.text}
        self.rgb = torch.zeros((1, *RGB_SHAPE), dtype=torch.uint8, device=device)
        self.host_rgb = torch.empty_like(self.rgb, device="cpu", pin_memory=self.rgb.is_cuda)
        self.language = torch.zeros((1, 768), device=device)
        self.hint = torch.zeros((1, 2), device=device)
        self.yaw = torch.zeros((1, 1), device=device)
        self.first = torch.zeros((1, 256), device=device)
        self.reset = torch.ones((1, 1), dtype=torch.bool, device=device)
        self.graph = None
        self.lock = threading.Lock()
        if graph:
            self.capture()

    def forward(self):
        z = self.model.encode(self.vision(self.rgb.permute(0, 3, 1, 2)))
        initial = torch.where(self.reset, z, self.first)
        xy, logits, _ = self.model.decode(z, initial, self.language, self.hint, self.yaw)
        return torch.cat((xy[0], logits.sigmoid(), initial[0]))

    @torch.inference_mode()
    def observe(self, rgb, command, initial, yaw):
        with self.lock:
            np.copyto(self.host_rgb[0].numpy(), rgb)
            self.rgb.copy_(self.host_rgb, non_blocking=True)
            self.language.copy_(self.text[command])
            self.hint.copy_(self.hints[command])
            self.yaw.fill_(yaw)
            self.reset.fill_(initial is None)
            if initial is not None:
                self.first.copy_(initial)
            if self.graph is None:
                values = self.forward()
            else:
                self.graph.replay()
                values = self.result
            if initial is None:
                initial = values[3:].clone()[None]
            out = values[:3].cpu().numpy().astype(float)
        return initial, out


class Navigator:
    def __init__(self, info, inference, planner=None):
        self.info = info
        self.inference = inference
        self.planner = planner
        self.sessions = OrderedDict()
        self.mapping = shuffle_text(inference.text) if "-shuffle-" in info["kind"] else None

    def predict(self, body, state):
        key = state["session"]
        step = state["step"]
        command = state["instruction"]
        previous = np.asarray(state["previous"], dtype=float)
        odom = np.asarray(state["odometry"], dtype=float)
        if (
            not isinstance(key, str)
            or not re.fullmatch("[0-9a-f]{32}", key)
            or type(step) is not int
            or step < 0
            or command not in self.inference.text
            or previous.shape != (3,)
            or odom.shape != (3,)
            or not np.isfinite([previous, odom]).all()
        ):
            raise ValueError("Invalid state")
        if step == 0:
            if key in self.sessions or odom.any() or previous.any():
                raise ValueError("Inconsistent initial state")
            initial, old, yaw = None, None, 0.0
        else:
            if key not in self.sessions:
                raise ValueError("Unknown session")
            expected, original, initial, old, yaw = self.sessions[key]
            if step != expected or original != command:
                raise ValueError("Out-of-order observation or instruction changed")
            yaw += odom[2]
        rgb = np.frombuffer(body, np.uint8, RGB_BYTES).reshape(RGB_SHAPE)
        observed = self.mapping[command] if self.mapping else command
        initial, out = self.inference.observe(rgb, observed, initial, yaw)
        waypoint = update_waypoint(old, odom, out[:2])
        if not np.isfinite(out).all():
            raise ValueError("Invalid model prediction")
        base = track(waypoint)
        stop = 1.0 if np.linalg.norm(waypoint) <= 0.65 else float(out[2])
        if self.planner is not None:
            ranges = np.frombuffer(body, "<f4", offset=RGB_BYTES).reshape(4, 8, 8)
            delta = self.planner(ranges, waypoint, base, previous)
        else:
            delta = base
        self.sessions[key] = (step + 1, command, initial, waypoint, yaw)
        self.sessions.move_to_end(key)
        if len(self.sessions) > 128:
            self.sessions.popitem(last=False)
        return {
            "delta": delta.tolist(),
            "stop": stop,
            "waypoint": waypoint.tolist(),
            "base": base.tolist(),
        }


def endpoint(nav):
    class Handler(handler(nav.info["kind"], None)):
        def do_GET(self):
            if self.path != "/health":
                return self.send_error(404)
            self.send_json(200, {"ok": True, **nav.info})

        def do_POST(self):
            if self.path != "/act":
                return self.send_error(404)
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if size != RGB_BYTES + (TOF_BYTES if nav.planner is not None else 0):
                    raise ValueError("Incorrect RGB/ToF length")
                state = json.loads(base64.b64decode(self.headers["X-State"], validate=True))
                result = nav.predict(self.rfile.read(size), state)
                self.send_json(200, result)
            except (KeyError, ValueError, TypeError) as exc:
                self.send_json(400, {"error": str(exc)})

    return Handler


@contextmanager
def serve(navigators, port):
    with ExitStack() as stack:
        servers = []
        for i, nav in enumerate(navigators):
            server = stack.enter_context(
                HTTPServer(("127.0.0.1", port + i if port else 0), endpoint(nav))
            )
            servers.append(server)
        for server, nav in zip(servers, navigators, strict=True):
            threading.Thread(target=server.serve_forever, args=(0.1,), daemon=True).start()
            stack.callback(server.shutdown)
            print(nav.info["kind"], "ready", server.server_port, flush=True)
        yield servers


def load(args):
    from scale_nav.visual_features import FrozenVision

    vision = FrozenVision("siglip", args.models).to(args.device)
    text = gather_text(args.root, "benchmark", "umt5")
    navigators = []
    for seed in args.seeds:
        path = args.checkpoints / f"wp-{seed}" / "best.pt"
        ckpt = load_dict(path)
        if ckpt["seed"] != seed or ckpt["kind"] not in ("endpoint_jepa", "endpoint_supervised"):
            raise ValueError("Wrong waypoint model")
        inf = Inference(vision, ckpt, text, args.device, args.cuda_graph)
        for mode in args.modes:
            tag = f"wp-{seed}" if mode == "direct" else f"wp-{mode}-{seed}"
            use_tof = mode in ("net", "brake", "tof")
            planner = None
            if use_tof:
                from scale_nav.tof_policy import LocalPlanner

                planner = LocalPlanner(args.tof_checkpoint, mode=mode)
            info = {
                "kind": tag,
                "checkpoint_sha256": digest(path),
                "seed": seed,
                "epoch": ckpt["epoch"],
                "planner": "tof" if use_tof else "direct",
                "text_split": "benchmark",
                "tof_sha256": digest(args.tof_checkpoint) if use_tof else None,
            }
            navigators.append(Navigator(info, inf, planner))
    return navigators


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "models", "checkpoints", "tof-checkpoint"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    modes = ["direct", "tof", "brake", "net", "shuffle"]
    p.add_argument("--modes", nargs="+", choices=modes, default=modes)
    p.add_argument("--port", type=int, default=19660)
    p.add_argument("--cuda-graph", action="store_true")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    torch.set_num_threads(1)
    with serve(load(args), args.port):
        threading.Event().wait()
