"""Collect actual planning callbacks or evaluate trained weights in YOPO-Simple."""

import argparse
import io
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import lru_cache, partial
from pathlib import Path
from unittest.mock import patch

import evaluate as native_eval
import native
import numpy as np
import torch

Frame = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


class Recorder(native_eval.YopoNet):
    """Capture actual planner calls without changing the selected primitive."""

    def __init__(self, config: dict, weight: io.BytesIO, *, sink: list[Frame]):
        """Install after warm-up so the first saved frame is the initial depth."""
        super().__init__(config, weight)
        self.policy.register_forward_hook(partial(self.capture, sink=sink))

    @staticmethod
    def capture(
        _,
        inputs: tuple[torch.Tensor, torch.Tensor],
        outputs: tuple[torch.Tensor, torch.Tensor],
        *,
        sink: list[Frame],
    ) -> None:
        """Store post-inpainting depth, primitive-frame state and all policy labels."""
        depth, state = inputs
        terminal, score = outputs
        sink.append(
            (
                (depth[0] * 255).round().byte().numpy(),
                state[0].numpy(),
                terminal[0].numpy(),
                score[0].numpy(),
            )
        )


@lru_cache(maxsize=16)
def weights(path: Path, expected_hash: str) -> bytes:
    """Verify once per worker before loading a fresh planner for each flight."""
    data = path.read_bytes()
    if native_eval.sha256(data) != expected_hash:
        raise ValueError(f"changed checkpoint {path}")
    return data


def episode(seed: int, *, args: argparse.Namespace, hashes: dict[str, str]) -> dict:
    """Share only the map within a pair, restarting the aircraft and controller."""
    scene = native.Scene(seed, args.maze)
    row = {"seed": seed, "map_sha256": scene.digest}
    frames: list[Frame] = []
    recorder = patch.object(native_eval, "YopoNet", partial(Recorder, sink=frames))
    for path in args.policies:
        weight = io.BytesIO(weights(path, hashes[path.stem]))
        with recorder if args.record else nullcontext():
            result, _ = native_eval.rollout(scene, weight, 25)
        row[path.stem] = result
        if args.record:
            if not frames or len(frames) != result["depth_frames"]:
                raise ValueError("invalid number of recorded frames")
            arrays = {k: np.stack(v) for k, v in zip(("depth", "obs", "end", "cost"), zip(*frames))}
            np.savez(args.out / f"{seed}.npz", **arrays)
    if len({row[name]["initial_sha256"] for name in hashes}) != 1:
        raise ValueError("paired initial observations differ")
    return row


def main() -> None:
    """Run one teacher with recording enabled or compare a group of policies."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policies", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--count", required=True, type=int)
    parser.add_argument("--maze", default=1, choices=(1, 5), type=int)
    parser.add_argument("--workers", default=8, type=int)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    names = [p.stem for p in args.policies]
    if (args.record and len(names) != 1) or len(set(names)) != len(names):
        parser.error("record one teacher or compare uniquely named policies")
    if args.count < 1 or args.workers < 1 or args.seed < 0 or args.seed + args.count > 2**31:
        parser.error("choose positive workers/count and nonnegative int32 seeds")
    args.out.mkdir(exist_ok=False, parents=True)
    hashes = {p.stem: native_eval.sha256(p.read_bytes()) for p in args.policies}
    report = {"maze": args.maze, "weights": hashes, "rows": []}
    with ProcessPoolExecutor(
        max_workers=min(args.workers, args.count),
        mp_context=mp.get_context("spawn"),
        initializer=native_eval.configure,
    ) as pool:
        run = partial(episode, args=args, hashes=hashes)
        for row in pool.map(run, range(args.seed, args.seed + args.count)):
            report["rows"].append(row)
            print(row["seed"], *(n + "=" + row[n]["center"] for n in names), flush=True)
    report["summary"] = native_eval.summary(report["rows"], names)
    (args.out / "report.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(report["summary"])


if __name__ == "__main__":
    main()
