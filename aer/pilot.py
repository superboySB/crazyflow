"""Export a direct attitude policy or time its one-frame host-to-host inference.

One instruction is looked up when the pilot is constructed. Each 20 Hz tick
uses one camera frame, the last ten entries of a Flight state and the previous
normalized command. Only the returned physical attitude goes to Flight.step.

    pilot = Pilot("tiny.pt", "fly to the blue door")
    output = pilot(rgb, state[0, 2:], previous)
    previous = output.normalized
    state = flight.step(output.attitude[None])
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter_ns
from typing import NamedTuple

import numpy as np
import torch

from aer.language import encode, prompts
from aer.model import Model
from aer.task import attitude, sensors


class Command(NamedTuple):
    """Crazyflow [roll, pitch, absolute yaw, thrust] in rad and N, stop probability and feedback."""

    attitude: np.ndarray
    stop: float
    normalized: np.ndarray


def _load(path: Path, text: Path | None) -> tuple[Model, int, torch.Tensor, dict[str, int]]:
    data = torch.load(path, map_location="cpu", weights_only=True)
    cfg = data["config"]
    model = Model(cfg["variant"], cfg["mode"])
    counts = {
        name: sum(p.numel() for p in child.parameters()) for name, child in model.named_children()
    }
    if data.get("deployed"):
        model.deploy()
    model.load_state_dict(data["model"], strict=True)
    pack = data if text is None else torch.load(text, map_location="cpu", weights_only=True)
    if pack.get("commands") != prompts():
        raise ValueError("Expected the aer.language command table, use --text for raw weights")
    vectors = pack["vectors"].float()
    if vectors.shape != (len(prompts()), 768) or not torch.allclose(
        vectors.norm(dim=-1), torch.ones(len(prompts())), atol=1e-5
    ):
        raise ValueError("Expected one unit SigLIP vector per instruction")
    # Check the training subset only. Never re-center using evaluation commands.
    if not torch.allclose(vectors[:12].mean(0), model.tangent.e_mean, atol=1e-6):
        raise ValueError("Text table does not match the policy's training mean")
    return model.eval(), data["step"], vectors, counts


@torch.inference_mode()
def export(checkpoint: Path, text: Path | None, destination: Path) -> None:
    """Bundle policy weights and prompts, checking reload via the standard evaluator."""
    from aer.evaluate import read_policy

    if destination.resolve() in {p.resolve() for p in (checkpoint, text) if p}:
        raise ValueError("Choose a separate deployment path")
    model, step, vectors, _ = _load(checkpoint, text)
    rng = torch.Generator().manual_seed(231)
    rgb = torch.randint(256, (2, 1, 3, 64, 96), generator=rng, dtype=torch.uint8)
    obs = torch.rand(2, 1, 14, generator=rng) * 2 - 1
    expected = model(rgb, obs, vectors[:2])[:2]
    bundle = {
        "config": {"variant": model.variant, "mode": model.mode},
        "step": step,
        "deployed": True,
        "model": model.deploy().state_dict(),
        "commands": prompts(),
        "vectors": vectors,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, destination)
    restored, _ = read_policy(destination, "cpu")
    torch.testing.assert_close(restored(rgb, obs, vectors[:2])[:2], expected, atol=0, rtol=0)


class Pilot:
    """Run batch-one predictions with a fixed instruction and explicit command feedback."""

    def __init__(
        self,
        checkpoint: Path | str,
        instruction: str,
        device: str = "cpu",
        text: Path | None = None,
        encoder: Path | None = None,
    ) -> None:
        """Load a deployment bundle or a training checkpoint plus its text table."""
        model, step, vectors, counts = _load(Path(checkpoint), text)
        self.net = model.deploy().to(device)
        if instruction in prompts():
            index = prompts().index(instruction)
            self.text = vectors[index : index + 1].clone().to(device)
        elif encoder is not None and instruction.strip():
            self.text = encode([instruction], encoder, device).to(device)
        else:
            raise ValueError("Uncached instruction. Supply --encoder with the frozen SigLIP files.")
        self.info = {
            "cached_instruction": instruction in prompts(),
            "variant": model.variant,
            "mode": model.mode,
            "step": step,
            "training_parameters": sum(counts.values()),
            "deployment_parameters": sum(p.numel() for p in self.net.parameters()),
            "parameters_by_module": counts,
            "training_only_parameters": counts.get("dynamics", 0),
            "text_table_bytes": vectors.nbytes,
            "selected_vector_bytes": self.text.nbytes,
        }

    @torch.inference_mode()
    def __call__(
        self, rgb: np.ndarray, onboard: np.ndarray, previous: np.ndarray | None = None
    ) -> Command:
        """Use RGB uint8, altitude, world velocity, RPY, body rates and normalized feedback.

        Supply meters, m/s, radians and rad/s. Omit previous on the first frame.
        The stop probability is raw. The rollout evaluator applies its own hold rule.
        """
        rgb = np.asarray(rgb)
        if rgb.shape == (64, 96, 3):
            rgb = rgb.transpose(2, 0, 1)
        if rgb.shape != (3, 64, 96) or rgb.dtype != np.uint8:
            raise ValueError("Expected uint8 RGB with shape (3,64,96) or (64,96,3)")
        state = np.zeros(12, dtype=np.float32)
        onboard = np.asarray(onboard, dtype=np.float32)
        if onboard.shape != (10,) or not np.isfinite(onboard).all():
            raise ValueError("Expected finite [z, vx, vy, vz, roll, pitch, yaw, wx, wy, wz]")
        state[2:] = onboard
        if previous is None:
            previous = np.zeros(4, dtype=np.float32)
        previous = np.asarray(previous, dtype=np.float32)
        if previous.shape != (4,) or not (np.abs(previous) <= 1).all():
            raise ValueError("Expected four previous normalized controls within [-1,1]")
        obs = sensors(state[None], previous[None])
        image = torch.from_numpy(np.ascontiguousarray(rgb)).to(self.text.device)
        telemetry = torch.from_numpy(obs).to(self.text.device)
        raw, logit, _ = self.net(image[None, None], telemetry[:, None], self.text)
        out = torch.cat((raw[0, 0].clamp(-1, 1), logit[0].sigmoid())).cpu().numpy()
        if not np.isfinite(out).all():
            raise FloatingPointError("Nonfinite prediction")
        return Command(attitude(out[:4]), float(out[4]), out[:4])


def benchmark(pilot: Pilot, warmup: int, iterations: int) -> dict:
    """Time complete blocking calls with synthetic inputs and no rendering or simulation."""
    if warmup < 1 or iterations < 1:
        raise ValueError("Use positive warmup and iteration counts")
    rgb = np.random.default_rng(231).integers(256, size=(3, 64, 96), dtype=np.uint8)
    onboard = np.zeros(10, np.float32)
    onboard[0] = 1.25
    previous = None
    for _ in range(warmup):
        previous = pilot(rgb, onboard, previous).normalized
    ms = np.empty(iterations)
    for i in range(iterations):
        start = perf_counter_ns()
        previous = pilot(rgb, onboard, previous).normalized
        # The CPU return of all five values synchronizes the CUDA stream every tick.
        ms[i] = (perf_counter_ns() - start) / 1e6
    device = pilot.text.device
    return {
        "scope": "Synthetic host RGB + telemetry to CPU rad/N and stop. No render or physics.",
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cpu_threads": torch.get_num_threads(),
        "batch": 1,
        "warmup": warmup,
        "iterations": iterations,
        "mean_ms": float(ms.mean()),
        "p50_ms": float(np.percentile(ms, 50)),
        "p95_ms": float(np.percentile(ms, 95)),
        "p99_ms": float(np.percentile(ms, 99)),
    }


def main() -> None:
    """Export or inspect an attitude policy and optionally time it or replay one input."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--text", type=Path, help="aer.language output for unbundled weights")
    parser.add_argument("--export", type=Path, help="Write a deployment bundle and check parity")
    parser.add_argument("--instruction", default=prompts()[0])
    parser.add_argument("--encoder", type=Path, help="SigLIP path for a new instruction")
    parser.add_argument("--input", type=Path, help="NPZ with rgb, onboard and optional previous")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.export:
        export(args.checkpoint, args.text, args.export)
    path = args.export or args.checkpoint
    pilot = Pilot(
        path, args.instruction, args.device, None if args.export else args.text, args.encoder
    )
    report = dict(pilot.info, checkpoint=str(path), file_bytes=path.stat().st_size)
    if args.input:
        with np.load(args.input) as data:
            cmd = pilot(data["rgb"], data["onboard"], data.get("previous"))
        report["command"] = {
            "roll_pitch_yaw_rad": cmd.attitude[:3].tolist(),
            "thrust_N": float(cmd.attitude[3]),
            "stop_probability": cmd.stop,
            "normalized": cmd.normalized.tolist(),
        }
    if args.benchmark:
        report["benchmark"] = benchmark(pilot, args.warmup, args.iterations)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
