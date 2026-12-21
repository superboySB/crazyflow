"""Serve frozen metric transition models with lightweight tracking on localhost."""

import argparse
import hashlib
import threading
from pathlib import Path

import numpy as np
import torch

from scale_nav.full_dataset import digest, load_dict
from scale_nav.metric_transition import load_policy
from scale_nav.student_client import RGB_SHAPE
from scale_nav.visual_features import FrozenVision
from scale_nav.waypoint import directional_hint
from scale_nav.waypoint_tracking import TRACKERS
from scripts.cache_reflected_text import reflect
from scripts.serve_full import Policy, text_table
from scripts.serve_waypoint import Navigator, serve, shuffle_text


class Inference(Policy):
    reactive = True

    @torch.inference_mode()
    def __init__(
        self, vision, checkpoint, table, mirrored, device, graph, additional=(), prior=None
    ):
        self.vision = vision
        for other in additional:
            for k in ("kind", "dual", "compass", "centered", "columns", "siglip_text"):
                if other.get(k) != checkpoint.get(k):
                    raise ValueError("Incompatible ensemble members")
            for k, v in checkpoint["text_fit"].items():
                if not torch.equal(v, other["text_fit"][k]):
                    raise ValueError("Ensemble members do not share the text projection")
        self.prior = prior
        if prior not in (None, "forecast", "copy"):
            raise ValueError("Unknown state update")
        if prior == "forecast" and (additional or checkpoint["kind"] != "metric_jepa"):
            raise ValueError("Action forecasting requires a single JEPA checkpoint")
        self.members = [
            load_policy(ck, keep_predictor=prior == "forecast").to(device)
            for ck in (checkpoint, *additional)
        ]
        text_kind = "siglip" if checkpoint.get("siglip_text") else "umt5"
        self.text = text_table(table, checkpoint["text_fit"], text_kind, device)
        self.mirror = mirrored is not None
        if self.mirror:
            flipped = text_table(mirrored, checkpoint["text_fit"], text_kind, device)
            self.text = {k: torch.cat([v, flipped[reflect(k)]]) for k, v in self.text.items()}
        self.hints = {}
        for k in self.text:
            group = [k, reflect(k)] if self.mirror else [k]
            self.hints[k] = torch.tensor([directional_hint(x) for x in group], device=device)
        self.rgb = torch.zeros((1, *RGB_SHAPE), device=device, dtype=torch.uint8)
        self.host_rgb = torch.empty_like(self.rgb, device="cpu", pin_memory=self.rgb.is_cuda)
        b = 2 if self.mirror else 1
        if prior:
            self.last = torch.zeros((b * len(self.members), 256), device=device)
            self.weight = torch.zeros((), device=device)
            self.motion = torch.zeros((1, 3), device=device)
            self.axes = torch.tensor([[1.0, 1.0, 1.0], [1.0, -1.0, -1.0]][:b], device=device)
            if prior == "forecast":
                self.mean = checkpoint["mean"].to(device)
                self.std = checkpoint["std"].to(device)
                if self.mean.shape != (3,) or self.std.shape != (3,) or (self.std <= 0).any():
                    raise ValueError("Invalid action normalization")
        self.language = torch.zeros((b, 768), device=device)
        self.hint = torch.zeros((b, 2), device=device)
        self.yaw = torch.zeros((1, 1), device=device)
        self.sign = torch.tensor([[1.0], [-1.0]][:b], device=device)
        self.zero = torch.zeros((b, 1, 3), device=device)
        self.graph = None
        self.lock = threading.Lock()
        if graph:
            self.capture()

    def forward(self):
        x = self.rgb.permute(0, 3, 1, 2)
        if self.mirror:
            x = torch.cat((x, x.flip(-1)))
        tokens = torch.cat([net(x) for net in self.vision], -1)
        hints = torch.cat([self.hint, self.yaw * self.sign], -1)
        outputs = []
        encoded = []
        for member, net in enumerate(self.members):
            current = net.encode(tokens)
            state = current
            if self.prior:
                encoded.append(current)
                n = current.shape[0]
                estimate = self.last[member * n : (member + 1) * n]
                if self.prior == "forecast":
                    action = (self.motion * self.axes - self.mean) / self.std
                    estimate = net.forecast(
                        self.last[:, None], net.action_encoder(action[:, None])
                    )[:, 0]
                state = torch.lerp(current, estimate, self.weight)
            outputs.append(net.decode(state[:, None], self.language, hints[:, None], self.zero))
        xy = torch.stack([out[0] for out in outputs]).mean(0)
        logits = torch.stack([out[1] for out in outputs])
        decision = torch.stack(
            (xy[:, 0, 0].mean(), (xy[:, 0, 1] * self.sign[:, 0]).mean(), logits.mean().sigmoid())
        )

        # Store the unmodified current tokens only. The fused state cannot feed back.
        return torch.cat([decision, *[x.flatten() for x in encoded]]) if self.prior else decision

    @torch.inference_mode()
    def observe(self, rgb, command, initial, yaw, previous):
        if initial is not None and not self.prior:
            raise ValueError("A metric policy cannot consume a start image")
        with self.lock:
            np.copyto(self.host_rgb[0].numpy(), rgb)
            self.rgb.copy_(self.host_rgb, non_blocking=True)
            self.language.copy_(self.text[command])
            self.hint.copy_(self.hints[command])
            self.yaw.fill_(yaw)
            if self.prior:
                self.motion.copy_(torch.as_tensor(previous, dtype=torch.float32)[None])
                if initial is None:
                    self.weight.zero_()
                    self.last.zero_()
                else:
                    self.last.copy_(initial)
                    self.weight.fill_(0.5)
            if self.graph is not None:
                self.graph.replay()
                out = self.result
            else:
                out = self.forward()
            result = out.cpu()
            memory = result[3:].view_as(self.last).clone() if self.prior else None
            return memory, result[:3].numpy().astype(float)


def load(args):
    table = load_dict(args.text)
    mirrored = load_dict(args.mirrored) if args.mirrored else None
    if args.controller == "transition":
        from scale_nav.tof_transition import TransitionPlanner as Planner
    else:
        from scale_nav.tof_foundation import FoundationPlanner as Planner
    planner = Planner(args.tof_checkpoint)
    cameras = {"siglip": FrozenVision("siglip", args.models).to(args.device)}
    navigators = []
    if len(args.seeds) != len(set(args.seeds)) or not set(args.seeds) <= set(range(3)):
        raise ValueError("Expected distinct seed IDs in 0..2")
    groups = [(s,) for s in args.seeds]
    if args.ensemble:
        groups.append((0, 1, 2))
    for group in groups:
        paths = [args.checkpoints / f"wp-{s}" / "best.pt" for s in group]
        members = list(map(load_dict, paths))
        checksums = list(map(digest, paths))
        seed = group[0] if len(group) == 1 else 3
        ck = members[0]
        if any(
            c["seed"] != s or c["kind"] not in {"metric_bc", "metric_jepa"}
            for c, s in zip(members, group, strict=True)
        ):
            raise ValueError("Invalid metric checkpoint")
        if ck["dual"] and "dinov2" not in cameras:
            cameras["dinov2"] = FrozenVision("dinov2", args.models).to(args.device)
        vision = [cameras[k] for k in (["siglip", "dinov2"] if ck["dual"] else ["siglip"])]
        tracker = getattr(args, "tracker", "carry")
        prior = tracker if tracker in ("forecast", "copy") else None
        if tracker == "forecast-zero":
            prior = "forecast"
        worker = Inference(
            vision, ck, table, mirrored, args.device, args.cuda_graph, members[1:], prior=prior
        )
        info = {
            "kind": f"wp-net-{seed}",
            "upper": ck["kind"],
            "text_sha256": digest(args.text),
            "mirror_sha256": digest(args.mirrored) if args.mirrored else None,
            "reactive": prior is None,
            "carry_waypoint": not args.direct,
            "compass": ck["compass"],
            "dual": ck["dual"],
            "centered": ck.get("centered", False),
            "checkpoint_sha256": checksums[0]
            if seed != 3
            else hashlib.sha256("".join(checksums).encode()).hexdigest(),
            "seed": seed,
            "epoch": ck["epoch"] if seed != 3 else 0,
            "planner": "tof",
            "controller": args.controller,
            "text_split": "custom" if args.custom else "benchmark",
            "tof_sha256": digest(args.tof_checkpoint),
        }
        if seed == 3:
            info["member_sha256"] = checksums
        info["shuffle"] = args.shuffle
        info["tracker"] = getattr(args, "tracker", "carry")
        nav = Navigator(info, worker, planner)
        if args.shuffle:
            nav.mapping = shuffle_text(worker.text)
        navigators.append(nav)
    return navigators


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("models", "checkpoints", "tof-checkpoint", "text"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--mirrored", type=Path)
    p.add_argument("--controller", choices=["transition", "foundation"], default="foundation")
    p.add_argument(
        "--custom", action="store_true", help="Publish a user-supplied instruction cache"
    )
    p.add_argument("--shuffle", action="store_true", help="Fixed instruction derangement per cache")
    p.add_argument(
        "--tracker",
        choices=(*TRACKERS, "lead", "forecast", "forecast-zero", "copy"),
        default="carry",
    )
    p.add_argument("--direct", action="store_true")
    p.add_argument("--fusion", nargs="+", help="For each seed serve these waypoint rules in order")
    p.add_argument("--cuda-graph", action="store_true")
    p.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    p.add_argument(
        "--ensemble", action="store_true", help="Append the mean of seeds 0..2 as policy ID 3"
    )
    p.add_argument("--port", type=int, default=20100)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if not args.seeds and not args.ensemble:
        p.error("At least one policy is required")
    torch.set_num_threads(1)
    navigators = load(args)
    if args.fusion:
        from scale_nav.reacquire import MODES
        from scale_nav.refocus import RULES

        if (
            args.tracker != "copy"
            or args.direct
            or args.shuffle
            or not set(args.fusion) <= set(RULES) | set(MODES)
        ):
            p.error("Expected named goal updates with --tracker copy")
        navigators = [
            Navigator(
                dict(nav.info, fusion=rule, **({"reacquire": True} if rule in MODES else {})),
                nav.inference,
                nav.planner,
            )
            for nav in navigators
            for rule in args.fusion
        ]
    with serve(navigators, args.port):
        threading.Event().wait()
