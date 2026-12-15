"""Serve BC or JEPA actions from a checkpoint and precomputed instruction embeddings."""

import argparse
import base64
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np

from scale_nav.student_client import RGB_SHAPE


def load_policy(checkpoint, language, device):
    import torch

    from scale_nav.short_vln import resize_rgb
    from scale_nav.student_model import Student

    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = Student(kind=ckpt["kind"])
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    mean = torch.tensor(ckpt["mean"], dtype=torch.float32, device=device)
    std = torch.tensor(ckpt["std"], dtype=torch.float32, device=device)
    if (
        mean.shape != (3,)
        or std.shape != (3,)
        or not torch.isfinite(mean).all()
        or not torch.isfinite(std).all()
        or (std <= 0).any()
    ):
        raise ValueError("Invalid training action statistics")
    language = torch.load(language, map_location="cpu", weights_only=True)
    text = {s: t.to(device=device, dtype=torch.float32) for s, t in language.items()}
    if not text or any(t.shape != (768,) for t in text.values()):
        raise ValueError("Expected instruction embeddings of shape [768]")

    @torch.inference_mode()
    def predict(rgb, instruction, previous):
        if instruction not in text:
            raise ValueError("Instruction missing from the language cache")
        image = torch.as_tensor(resize_rgb(rgb), device=device).unsqueeze(0)
        prev = (torch.as_tensor(previous, device=device) - mean) / std
        action, logits = model.act(image, text[instruction][None], prev[None])
        if action.shape != (1, 3) or logits.shape != (1,):
            raise RuntimeError("Invalid student action or STOP shape")
        return (action[0] * std + mean).tolist(), logits[0].sigmoid().item()

    return ckpt["kind"], predict


def handler(kind, predict):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send_json(self, status, value):
            raw = json.dumps(value, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path != "/health":
                return self.send_error(404)
            self.send_json(200, {"ok": True, "kind": kind})

        def do_POST(self):
            if self.path != "/act":
                return self.send_error(404)
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 1_000_000:
                    raise ValueError("Invalid request length")
                data = json.loads(self.rfile.read(size))
                if not isinstance(data, dict) or set(data) != {
                    "instruction",
                    "rgb_b64",
                    "previous",
                }:
                    raise ValueError("Expected an instruction, RGB and previous command")
                if not isinstance(data["instruction"], str) or not data["instruction"].strip():
                    raise ValueError("Invalid instruction")
                raw = base64.b64decode(data["rgb_b64"], validate=True)
                rgb = np.frombuffer(raw, dtype=np.uint8).reshape(RGB_SHAPE)
                prev = np.asarray(data["previous"], dtype=np.float32)
                if prev.shape != (3,) or not np.isfinite(prev).all():
                    raise ValueError("Invalid previous command")
                delta, probability = predict(rgb, data["instruction"], prev)
                self.send_json(200, {"delta": delta, "stop_probability": probability})
            except (ValueError, TypeError) as exc:
                self.send_json(400, {"error": str(exc)})

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--language", required=True)
    parser.add_argument("--port", type=int, default=8630)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    kind, predict = load_policy(args.checkpoint, args.language, args.device)
    with HTTPServer(("127.0.0.1", args.port), handler(kind, predict)) as server:
        print(f"{kind} ready on http://127.0.0.1:{args.port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
