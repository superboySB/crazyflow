"""Direct closed-loop evaluation. No navigation controller between the policy and Flight.step."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from itertools import product
from pathlib import Path

import numpy as np
import torch

from aer.bridge import RemoteFlight
from aer.language import prompts
from aer.model import Model
from aer.physics import Flight
from aer.render import render
from aer.task import HZ, STEPS, Cases, arrived, attitude, contact, obstruction, sample, sensors

HOLD = 10
MODES = (
    "normal",
    "unseen",
    "swap",
    "blank",
    "hide",
    "mono",
    "delay",
    "noise",
    "swap_query",
    "swap_tangent",
    "stress",
    "stack",
    "hide_front",
    "hide_back",
)


def read_policy(path: Path, device: str) -> tuple[Model, int]:
    """Accept either training weights or an exported flight policy."""
    data = torch.load(path, map_location="cpu", weights_only=True)
    cfg = data["config"]
    net = Model(cfg["variant"], cfg["mode"])
    if data.get("deployed"):
        net.deploy()
    net.load_state_dict(data["model"])
    return net.deploy().to(device), data["step"]


def metrics(record: dict[str, np.ndarray]) -> dict[str, int | float | None]:
    """Count failures, paired successes and straight-path obstructions."""
    codes = record["outcome"]
    ok = codes == "S"
    length = record["length"]
    both = ok.reshape(-1, 2).all(1)
    blocked = record["blocked"]
    indices = np.arange(len(ok))
    last = record["state"][indices, length]
    err = np.linalg.norm(last[:, :3] - record["goal"], axis=1)
    # Door colours are paired within the same room. The opposite door is the other row.
    wrong = arrived(last, record["goal"][indices ^ 1]) & (codes == "F")
    return dict(
        n=len(codes),
        success=int(ok.sum()),
        both=int(both.sum()),
        collision=int((codes == "C").sum()),
        timeout=int((codes == "T").sum()),
        false_stop=int((codes == "F").sum()),
        opposite=int(wrong.sum()),
        blocked_n=int(blocked.sum()),
        blocked_ok=int((ok & blocked).sum()),
        blocked_collision=int(((codes == "C") & blocked).sum()),
        error_m=round(float(err.mean()), 5),
        time_s=round(float(length[ok].mean() / HZ), 4) if ok.any() else None,
    )


@torch.inference_mode()
def run(
    flight: Flight | RemoteFlight,
    net: Model,
    vectors: torch.Tensor,
    cases: Cases,
    mode: str = "normal",
    steps: int = STEPS,
) -> dict[str, np.ndarray]:
    """Run a closed-loop batch, keeping obstacle geometry fixed in all ablations."""
    if mode not in MODES:
        raise ValueError(f"Unknown observation mode: {mode}")
    scene, initial, goal, instruction = cases
    n = len(scene)
    device = vectors.device
    cameras = torch.as_tensor(scene, device=device).clone()
    if mode in ("hide_front", "hide_back") and cameras.shape[1] != 23:
        raise ValueError("Use the slalom layout to hide one cabinet")
    if mode in ("hide", "hide_front"):
        cameras[:, 12] = 0
    if mode in ("hide", "hide_back"):
        cameras[:, 22::5] = 0
    perturbation = None
    if mode in ("stress", "stack"):
        from aer.stress import Perturbation

        perturbation = Perturbation(n, device)
    commands = instruction.copy()
    if mode == "swap":
        commands ^= 1
    if mode == "unseen":
        commands = 14 + commands % 2
    text = vectors[commands]
    if mode == "blank":
        text = vectors[:12].mean(0, keepdim=True).expand_as(text)
    overrides = {}
    if mode == "swap_query":
        overrides["query_text"] = vectors[instruction ^ 1]
    if mode == "swap_tangent":
        overrides["query_text"] = text
        text = vectors[instruction ^ 1]
    state = flight.reset(initial)
    previous = np.zeros((n, 4), np.float32)
    codes = np.full(n, "T", dtype="U1")
    length = np.full(n, steps, np.int32)
    confirm = np.zeros(n, int)
    dwell = np.zeros(n, int)
    states = np.zeros((n, steps + 1, 12), np.float32)
    actions = np.zeros((n, steps, 4), np.float32)
    stop = np.zeros((n, steps), np.float32)
    states[:, 0] = state
    lagged = None
    rng = torch.Generator(device=device).manual_seed(83105)
    for i in range(steps):
        onboard = torch.as_tensor(sensors(state, previous), device=device)
        rgb = render(cameras, torch.as_tensor(state.copy(), device=device))
        if mode == "mono":
            rgb = rgb.float().mean(1, keepdim=True).byte().expand_as(rgb)
        if perturbation is not None:
            rgb, onboard = perturbation(rgb, onboard)
        if mode in ("delay", "stack"):
            # One camera frame of latency. The telemetry remains current.
            lagged, rgb = rgb, rgb if lagged is None else lagged
        if mode == "noise":
            # Pixel noise and simulated errors AFTER coordinate conversion.
            def perturb(x: torch.Tensor) -> torch.Tensor:
                return torch.randn(x.shape, device=device, generator=rng)

            rgb = (rgb.float() + 5 * perturb(rgb)).round().clamp(0, 255).byte()
            sigma = onboard.new_tensor(
                [0.03, 0.03, 0.09, 0.06, 0.025, 0.025, 0.01, 0.02, 0.02, 0.02]
            )
            onboard[:, :10] += sigma * perturb(onboard[:, :10])
        val, logit, _ = net(rgb[:, None], onboard[:, None], text, **overrides)
        out = torch.cat((val[:, 0].clamp(-1, 1), logit.sigmoid()), dim=1).cpu().numpy()
        action, prob = out[:, :4], out[:, 4]
        active = codes == "T"
        action[~active] = 0
        if not np.isfinite(out).all():
            raise FloatingPointError("Nonfinite prediction")
        step = flight.step(attitude(action))
        hit = contact(scene, flight.trace).any(0)
        previous = action
        confirm = np.where(prob >= 0.5, confirm + 1, 0)
        dwell = np.where(arrived(step, goal), dwell + 1, 0)
        finish = active & (hit | (confirm >= HOLD))
        length[finish] = i + 1
        codes[finish] = np.where(hit, "C", np.where(dwell >= HOLD, "S", "F"))[finish]
        state = np.where(active[:, None], step, state)
        states[:, i + 1] = state
        actions[:, i] = action
        stop[:, i] = prob
        if np.all(codes != "T"):
            states[:, i + 2 :] = state[:, None]
            break
    return dict(
        scene=scene,
        initial=initial,
        goal=goal,
        instruction=instruction,
        command=commands,
        state=states,
        action=actions,
        stop=stop,
        length=length,
        outcome=codes,
        blocked=obstruction(scene, initial, goal),
    )


def evaluate(a: argparse.Namespace) -> None:
    """Write a scorecard and, by default, complete flight records for replay."""
    a.out.mkdir(exist_ok=True, parents=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    pack = torch.load(a.text, map_location="cpu", weights_only=True)
    if pack["commands"] != prompts():
        raise ValueError("Text mismatch")
    vectors = pack["vectors"].to(a.device)
    layouts = [a.layout] if isinstance(a.layout, str) else a.layout
    names = [(p.parent.name, p.stem) for p in a.checkpoints]
    if len(set(names)) != len(names):
        raise ValueError("Use distinct checkpoint directory/file names to avoid output collisions")
    index = getattr(a, "index", 0)
    steps = getattr(a, "steps", STEPS)
    if steps < HOLD:
        raise ValueError("Evaluation must permit a complete stopping window")
    init = sample(a.count, a.split[0], index, layout=layouts[0])[1]
    flight = RemoteFlight(init, a.port) if a.port else Flight(init)
    try:
        for path in a.checkpoints:
            net, step = read_policy(path, a.device)
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            for split, layout in product(a.split, layouts):
                cases = sample(a.count, split, index, layout=layout)
                for mode in a.modes:
                    key = f"{path.parent.name}-{path.stem}-{split}-{mode}"
                    if layout != "center":
                        key += "-" + layout
                    if index:
                        key += f"-i{index}"
                    if steps != STEPS:
                        key += f"-t{steps}"
                    if a.summary_only and (a.out / (key + ".npz")).exists():
                        raise FileExistsError(
                            f"Use a fresh summary directory to preserve {key}.npz"
                        )
                    start = time.monotonic()
                    rec = run(flight, net, vectors, cases, mode, steps=steps)
                    m = metrics(rec)
                    meta = dict(
                        split=split,
                        layout=layout,
                        mode=mode,
                        step=step,
                        sha256=sha,
                        parameters=sum(p.numel() for p in net.parameters()),
                        **m,
                    )
                    if index:
                        meta["index"] = index
                    if steps != STEPS:
                        meta["steps"] = steps
                    print(key, round(time.monotonic() - start, 2), meta, flush=True)
                    if not a.summary_only:
                        np.savez_compressed(a.out / (key + ".npz"), **rec)
                    (a.out / (key + ".json")).write_text(json.dumps(meta, indent=2) + "\n")
    finally:
        flight.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoints", nargs="+", type=Path)
    p.add_argument("--text", type=Path, default=Path("/nav/runs/prompts.pt"))
    p.add_argument("--out", type=Path, default=Path("/nav/runs/evaluation"))
    p.add_argument(
        "--split",
        nargs="+",
        choices=["validation", "test", "shift", "final", "hard", "confirm", "repeat"],
        default=["validation"],
    )
    p.add_argument("--modes", nargs="+", choices=MODES, default=["normal"])
    p.add_argument(
        "--layout",
        choices=("center", "mixed", "tall", "flank", "wide", "slalom", "parallel", "routes"),
        nargs="+",
        default=["center"],
    )
    p.add_argument("--count", type=int, default=512)
    p.add_argument("--index", type=int, default=0, help="Independent room draw within each split")
    p.add_argument("--steps", type=int, default=STEPS, help="Control ticks, default 170 at 20 Hz")
    p.add_argument("--port", type=int)
    p.add_argument("--device", default="cuda")
    p.add_argument("--summary-only", action="store_true")
    evaluate(p.parse_args())
