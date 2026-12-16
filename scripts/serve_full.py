"""Serve independent full-data NAV policies on consecutive loopback ports."""

import argparse
import math
import re
import threading
from contextlib import ExitStack, contextmanager
from http.server import HTTPServer
from pathlib import Path

import numpy as np
import torch

from scale_nav.full_dataset import digest, gather_text, load_dict
from scale_nav.full_student import make_model, transform_text
from scale_nav.student_client import BINARY_HEADER, MAX_TEXT_BYTES, RGB_SHAPE
from scale_nav.visual_features import VARIANTS, FrozenVision
from scripts.serve_student import handler


def text_table(cache, fit, kind, device):
    width = {"siglip": 768, "umt5": 4096}[kind]
    if not cache or fit["center"].shape != (width,) or fit["directions"].shape != (width, 768):
        raise ValueError("Missing text or incompatible training projection")
    keys = sorted(cache)
    raw = torch.stack([cache[key] for key in keys])
    if raw.shape != (len(keys), width):
        raise ValueError("Unexpected text embedding shape")
    projection = {k: t.to(device) for k, t in fit.items()}
    features = transform_text(raw.to(device), projection)
    if not torch.isfinite(features).all():
        raise ValueError("Non-finite text features")
    return dict(zip(keys, features.split(1), strict=True))


class Policy:
    """One server worker owns both its CUDA graph and its reusable input buffers."""

    @torch.inference_mode()
    def __init__(self, vision, checkpoint, text, device, use_graph):
        self.vision = vision
        self.model = make_model(
            checkpoint["variant"], checkpoint["seed"], checkpoint.get("kind", "jepa")
        )
        self.model.load_state_dict(checkpoint["model"])
        self.model.requires_grad_(False).eval().to(device)
        self.text = text
        self.mean, self.std = (
            checkpoint[key].to(device=device, dtype=torch.float32) for key in ("mean", "std")
        )
        if (
            self.mean.shape != (3,)
            or self.std.shape != (3,)
            or not torch.isfinite(self.mean).all()
            or not torch.isfinite(self.std).all()
            or (self.std <= 0).any()
        ):
            raise ValueError("Invalid training action statistics")
        # Match full_features.batches() exactly. Keep RGB uint8 and channels-last storage.
        self.rgb = torch.zeros((1, *RGB_SHAPE), dtype=torch.uint8, device=device)
        self.prev = torch.zeros((1, 3), device=device)
        self.language = next(iter(text.values())).clone()
        self.host_rgb = torch.empty_like(self.rgb, device="cpu", pin_memory=self.rgb.is_cuda)
        self.host_prev = torch.empty_like(self.prev, device="cpu", pin_memory=self.rgb.is_cuda)
        self.graph = None
        if use_graph:
            self.capture()

    def forward(self):
        tokens = self.vision(self.rgb.permute(0, 3, 1, 2))
        prev = (self.prev - self.mean) / self.std
        delta, logits = self.model.act(tokens, self.language, prev)
        return torch.cat((delta[0] * self.std + self.mean, logits.sigmoid()))

    def capture(self):
        if not self.rgb.is_cuda:
            raise ValueError("--cuda-graph requires a CUDA device")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                expected = self.forward()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.result = self.forward()
        self.graph.replay()
        torch.testing.assert_close(self.result, expected, rtol=1e-5, atol=1e-6)

    @torch.inference_mode()
    def predict(self, rgb, instruction, previous):
        if instruction not in self.text:
            raise ValueError("Instruction missing from the selected text split")
        np.copyto(self.host_rgb[0].numpy(), rgb)
        np.copyto(self.host_prev[0].numpy(), previous)
        self.rgb.copy_(self.host_rgb, non_blocking=True)
        self.prev.copy_(self.host_prev, non_blocking=True)
        self.language.copy_(self.text[instruction])
        if self.graph is None:
            output = self.forward()
        else:
            self.graph.replay()
            output = self.result
        values = output.tolist()
        if len(values) != 4 or not np.isfinite(values).all():
            raise ValueError("Invalid action or STOP probability")
        return values[:3], values[3]


def parse_policies(specs, port):
    policies = {}
    if not specs or not 1 <= port <= 65536 - len(specs):
        raise ValueError("Supply policies and a valid range of consecutive ports")
    for spec in specs:
        name, _, path = spec.partition("=")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) or not path or name in policies:
            raise ValueError("Expected unique NAME=CHECKPOINT entries")
        policies[name] = Path(path)
    return policies


def load_policies(paths, root, models, split, device, use_graph):
    trunks, caches, policies = {}, {}, {}
    for name, path in paths.items():
        checkpoint = load_dict(path)
        vision, language = VARIANTS[checkpoint["variant"]]
        if vision not in trunks:
            trunks[vision] = FrozenVision(vision, models).to(device)
        if language not in caches:
            caches[language] = gather_text(root, split, language)
        text = text_table(caches[language], checkpoint["text_fit"], language, device)
        policy = Policy(trunks[vision], checkpoint, text, device, use_graph)
        policy.info = {
            "kind": name,
            "variant": checkpoint["variant"],
            "seed": checkpoint["seed"],
            "epoch": checkpoint["epoch"],
            "checkpoint_sha256": digest(path),
            "text_split": split,
            "cuda_graph": use_graph,
        }
        policies[name] = policy
        print("Loaded", policy.info, flush=True)
    return policies


def request_handler(policy):
    class Handler(handler(policy.info["kind"], policy.predict)):
        def do_GET(self):
            if self.path != "/health":
                return self.send_error(404)
            self.send_json(200, {"ok": True, "binary": True, **policy.info})

        def do_POST(self):
            if self.path != "/act-binary":
                return super().do_POST()
            try:
                if self.headers.get_content_type() != "application/octet-stream":
                    raise ValueError("Expected a binary request")
                size = int(self.headers.get("Content-Length", "0"))
                fixed = BINARY_HEADER.size + math.prod(RGB_SHAPE)
                if not fixed < size <= fixed + MAX_TEXT_BYTES:
                    raise ValueError("Invalid request length")
                raw = self.rfile.read(size)
                if len(raw) != size:
                    raise ValueError("Truncated binary request")
                x, y, yaw, n = BINARY_HEADER.unpack_from(raw)
                if size != fixed + n:
                    raise ValueError("Invalid instruction or RGB length")
                offset = BINARY_HEADER.size + n
                instruction = raw[BINARY_HEADER.size : offset].decode("utf-8")
                previous = np.asarray([x, y, yaw], dtype=np.float32)
                if not instruction.strip() or not np.isfinite(previous).all():
                    raise ValueError("Invalid instruction or previous command")
                rgb = np.frombuffer(raw, dtype=np.uint8, offset=offset).reshape(RGB_SHAPE)
                delta, probability = policy.predict(rgb, instruction, previous)
                self.send_json(200, {"delta": delta, "stop_probability": probability})
            except (ValueError, TypeError) as exc:
                self.send_json(400, {"error": str(exc)})

    return Handler


@contextmanager
def running(policies, port):
    # Bind every endpoint first. A busy port must fail the entire launch.
    with ExitStack() as stack:
        servers = {
            name: stack.enter_context(HTTPServer(("127.0.0.1", i), request_handler(policy)))
            for i, (name, policy) in enumerate(policies.items(), start=port)
        }
        for name, server in servers.items():
            worker = threading.Thread(target=server.serve_forever, args=(0.1,), daemon=True)
            worker.start()
            stack.callback(server.shutdown)
            print(f"{name} ready on http://127.0.0.1:{server.server_port}", flush=True)
        yield servers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Directory containing text/")
    parser.add_argument("--models", type=Path, help="Pretrained trunks, default ROOT/../../models")
    parser.add_argument("--text-split", choices=["benchmark", "simulation"], default="benchmark")
    parser.add_argument("--policy", action="append", required=True, metavar="NAME=CHECKPOINT")
    parser.add_argument("--port", type=int, default=8660)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--cuda-graph", action="store_true")
    args = parser.parse_args()
    paths = parse_policies(args.policy, args.port)
    models = args.models or args.root.resolve().parent.parent / "models"
    policies = load_policies(
        paths, args.root, models, args.text_split, args.device, args.cuda_graph
    )
    with running(policies, args.port):
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
