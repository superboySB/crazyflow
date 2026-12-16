"""Serve fixed image goals on the loopback StudentClient protocol.

The instruction field carries a verified image-file SHA-256 lookup key only.
Neither that key nor manifest metadata is passed to the model.
"""

import argparse
import hashlib
import io
import json
import re
import threading
from pathlib import Path

import numpy as np
import torch

from scale_nav.full_dataset import digest, load_dict
from scale_nav.image_goal import make_model
from scale_nav.student_client import RGB_SHAPE
from scale_nav.visual_features import WIDTH, FrozenVision
from scripts.calibrate_image_stop import PROTOCOL, RADIUS_M, similarity
from scripts.serve_full import Policy, parse_policies, running


def read_goals(folder):
    """Validate the task-to-image mapping, then discard all task identifiers."""
    folder = folder.resolve()
    data = (folder / "manifest.json").read_bytes()
    rows = json.loads(data)["rows"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected at least one image goal")
    seen, images = set(), {}
    for row in rows:
        key = row["scene"], row["episode"]
        if not all(isinstance(x, str) and x.strip() for x in key) or key in seen:
            raise ValueError("Invalid or duplicate image goal task")
        seen.add(key)
        path = Path(row["file"])
        file = (folder / path).resolve()
        if path.is_absolute() or not file.is_relative_to(folder) or path.suffix != ".npy":
            raise ValueError("Expected a relative .npy path inside the image goal directory")
        sha = row["sha256"]
        if not isinstance(sha, str) or not re.fullmatch("[a-f0-9]{64}", sha):
            raise ValueError("Expected a lowercase image SHA-256")
        raw = file.read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError(f"Goal image SHA-256 mismatch for {path}")
        if sha not in images:
            image = np.load(io.BytesIO(raw), allow_pickle=False)
            if (
                not isinstance(image, np.ndarray)
                or image.dtype != np.uint8
                or image.shape != RGB_SHAPE
            ):
                raise ValueError(f"Expected uint8 RGB {RGB_SHAPE} in {path}")
            images[sha] = image
    return images, hashlib.sha256(data).hexdigest()


@torch.inference_mode()
def goal_table(vision, images, width, device):
    # Use the same batch size, storage order and preprocessing as the live observation.
    keys = list(images)
    tokens = torch.cat(
        [
            vision(
                torch.as_tensor(np.ascontiguousarray(images[k]), device=device)[None].permute(
                    0, 3, 1, 2
                )
            )
            for k in keys
        ]
    )
    if (
        tokens.shape != (len(keys), 17, width)
        or tokens.dtype != torch.float16
        or not torch.isfinite(tokens).all()
    ):
        raise ValueError("Invalid image goal features")
    return dict(zip(keys, tokens.split(1), strict=True))


class ImagePolicy(Policy):
    """Reuse the parent graph capture and transport with an image-only actor."""

    @torch.inference_mode()
    def __init__(self, vision, checkpoint, goals, device, use_graph, threshold=None):
        self.threshold = threshold
        self.vision = vision
        self.goals = goals
        self.model = make_model(checkpoint["variant"], checkpoint["seed"])
        self.model.load_state_dict(checkpoint["model"])
        self.model.requires_grad_(False).eval().to(device)
        self.mean, self.std = (
            checkpoint[k].to(device=device, dtype=torch.float32) for k in ("mean", "std")
        )
        if (
            self.mean.shape != (3,)
            or self.std.shape != (3,)
            or not torch.isfinite(self.mean).all()
            or not torch.isfinite(self.std).all()
            or (self.std <= 0).any()
        ):
            raise ValueError("Invalid training action statistics")
        self.rgb = torch.zeros((1, *RGB_SHAPE), dtype=torch.uint8, device=device)
        self.prev = torch.zeros((1, 3), device=device)
        self.goal = next(iter(goals.values())).clone()
        self.host_rgb = torch.empty_like(self.rgb, device="cpu", pin_memory=self.rgb.is_cuda)
        self.host_prev = torch.empty_like(self.prev, device="cpu", pin_memory=self.rgb.is_cuda)
        self.graph = None
        if use_graph:
            self.capture()

    def forward(self):
        current = self.vision(self.rgb.permute(0, 3, 1, 2))
        previous = (self.prev - self.mean) / self.std
        delta, logits = self.model.act(current, self.goal, previous)
        if self.threshold is None:
            stop = logits.sigmoid()
        else:
            stop = (similarity(current, self.goal) >= self.threshold).float()
        return torch.cat((delta[0] * self.std + self.mean, stop))

    @torch.inference_mode()
    def predict(self, rgb, key, previous):
        if key not in self.goals:
            raise ValueError("Unknown image goal SHA-256")
        np.copyto(self.host_rgb[0].numpy(), rgb)
        np.copyto(self.host_prev[0].numpy(), previous)
        self.rgb.copy_(self.host_rgb, non_blocking=True)
        self.prev.copy_(self.host_prev, non_blocking=True)
        self.goal.copy_(self.goals[key])
        if self.graph is None:
            output = self.forward()
        else:
            self.graph.replay()
            output = self.result
        values = output.tolist()
        if len(values) != 4 or not np.isfinite(values).all():
            raise ValueError("Invalid image policy output")
        return values[:3], values[3]


def visual_thresholds(path):
    if path is None:
        return {}, None
    data = path.read_bytes()
    report = json.loads(data)
    if (
        report["protocol"] != PROTOCOL
        or report["split"] != "simulation-val"
        or report["radius_m"] != RADIUS_M
        or report["stop_rule"] != "score >= threshold"
        or set(report["variants"]) != set(WIDTH)
    ):
        raise ValueError("Unexpected visual STOP calibration")
    thresholds = {key: row["threshold"] for key, row in report["variants"].items()}
    if any(
        type(t) not in (float, int) or not -1.00001 <= t <= 1.00001 for t in thresholds.values()
    ):
        raise ValueError("Invalid visual STOP threshold")
    return thresholds, hashlib.sha256(data).hexdigest()


def load_policies(paths, models, goals, device, use_graph, visual_stop=None):
    thresholds, visual_sha = visual_thresholds(visual_stop)
    images, manifest_sha = read_goals(goals)
    shared = {}
    policies = {}
    for name, path in paths.items():
        checkpoint = load_dict(path)
        variant = checkpoint["variant"]
        if variant not in WIDTH:
            raise ValueError(f"Unsupported image backbone: {variant}")
        if variant not in shared:
            vision = FrozenVision(variant, models).to(device)
            shared[variant] = vision, goal_table(vision, images, WIDTH[variant], device)
        vision, features = shared[variant]
        policy = ImagePolicy(
            vision, checkpoint, features, device, use_graph, thresholds.get(variant)
        )
        policy.info = {
            "kind": name,
            "variant": variant,
            "seed": checkpoint["seed"],
            "epoch": checkpoint["epoch"],
            "checkpoint_sha256": digest(path),
            "text_split": "image_goal",
            "goal_manifest_sha256": manifest_sha,
            "visual_stop_sha256": visual_sha,
            "cuda_graph": use_graph,
        }
        policies[name] = policy
        print("Loaded", policy.info, flush=True)
    return policies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, required=True, help="Full data root for locating models"
    )
    parser.add_argument("--models", type=Path, help="Pretrained trunks, default ROOT/../../models")
    parser.add_argument("--goals", type=Path, required=True, help="Folder containing manifest.json")
    parser.add_argument("--policy", action="append", required=True, metavar="NAME=CHECKPOINT")
    parser.add_argument("--port", type=int, default=8660)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--cuda-graph", action="store_true")
    parser.add_argument(
        "--visual-stop", type=Path, help="Optional validation-calibrated proximity JSON"
    )
    args = parser.parse_args()
    paths = parse_policies(args.policy, args.port)
    models = args.models or args.root.resolve().parent.parent / "models"
    policies = load_policies(
        paths, models, args.goals, args.device, args.cuda_graph, args.visual_stop
    )
    with running(policies, args.port):
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
