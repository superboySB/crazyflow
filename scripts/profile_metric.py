"""Time the release controller on fixed-size synthetic sensor buffers, excluding transport."""

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from scale_nav.student_client import RGB_SHAPE
from scripts.serve_metric import load


def main(root, output, mode):
    torch.set_num_threads(1)
    bc = mode == "bc"
    assets = Path(__file__).resolve().parents[1] / "assets"
    config = SimpleNamespace(
        models=root / "models",
        controller="transition",
        checkpoints=assets / ("metric-bc" if bc else "metric"),
        seeds={"single": [0], "ensemble": [], "bc": [2]}[mode],
        ensemble=mode == "ensemble",
        tof_checkpoint=assets
        / "tof"
        / ("supervised-recovery.pt" if bc else "transition-recovery.pt"),
        text=root / "runs/vla/text/benchmark-umt5.pt",
        mirrored=root / "runs/dec20/reflected-eval.pt",
        device="cuda",
        cuda_graph=True,
        direct=False,
        custom=False,
        shuffle=False,
    )
    (nav,) = load(config)
    rng = np.random.default_rng(231)
    frames = [
        rng.integers(0, 256, RGB_SHAPE, dtype=np.uint8).tobytes()
        + rng.uniform(0.1, 4.0, (4, 8, 8)).astype("<f4").tobytes()
        for _ in range(16)
    ]
    state = {
        "session": "a" * 32,
        "instruction": min(nav.inference.text),
        "previous": [0.0, 0.0, 0.0],
        "odometry": [0.0, 0.0, 0.0],
    }
    elapsed = []
    for i in range(1050):
        state["step"] = i
        start = time.perf_counter()
        nav.predict(frames[i % 16], state)
        elapsed.append((time.perf_counter() - start) * 1000)
    result = {
        "mode": mode,
        "device": torch.cuda.get_device_name(),
        "n": 1000,
        "warmup": 50,
        "p50_ms": float(np.median(elapsed[50:])),
        "p95_ms": float(np.percentile(elapsed[50:], 95)),
        "torch_peak_mib": torch.cuda.max_memory_allocated() / 2**20,
        "policy": nav.info,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(result["device"], mode, result["p50_ms"], result["p95_ms"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("/nav"))
    p.add_argument("--mode", choices=["single", "ensemble", "bc"], required=True)
    p.add_argument("--output", type=Path, required=True)
    main(**vars(p.parse_args()))
