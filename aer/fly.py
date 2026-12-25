"""Follow one text instruction in a Crazyflow room with two coloured doors.

    python -m aer.fly --checkpoint tiny.pt --room 2 \
        --instruction "fly to the blue door" --out flight.mp4

The simulator supplies the camera and checks collisions. After flight we
compare the trajectory with the hover points 0.65 m in front of each door.
Pilot timings include the first tick and data transfers, excluding rendering,
physics, video encoding and one-time instruction lookup.
"""

from __future__ import annotations

import argparse
import json
from collections import deque
from contextlib import closing
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from aer.bridge import RemoteFlight
from aer.evaluate import HOLD
from aer.holdout import CONTROLS, LAYOUTS
from aer.holdout import sample as held_out
from aer.language import COLORS
from aer.physics import Flight
from aer.pilot import Pilot
from aer.render import render
from aer.task import HZ, STEPS, arrived, contact, sample


def _video(out: Path, frames: list[np.ndarray]) -> None:
    """Enlarge the actual policy inputs 8× with one frame per control tick."""
    import av
    from PIL import Image

    out.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(out), "w", options={"movflags": "+faststart"}) as file:
        stream = file.add_stream("libx264", rate=HZ)
        stream.width, stream.height = 768, 512
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "16", "preset": "fast", "threads": "4"}
        for rgb in frames:
            image = Image.fromarray(rgb.transpose(1, 2, 0))
            image = image.resize((768, 512), Image.Resampling.BICUBIC)
            for packet in stream.encode(av.VideoFrame.from_image(image)):
                file.mux(packet)
        for packet in stream.encode():
            file.mux(packet)


def fly(
    pilot: Pilot,
    room: int = 2,
    split: str = "validation",
    out: Path | None = None,
    port: int | None = None,
    layout: str = "mixed",
    count: int = 1024,
    draw: int = 0,
) -> dict:
    """Run one command without turning any words into target coordinates or labels."""
    if count < 2 or count % 2 or not 0 <= room < count // 2:
        raise ValueError("Use an even episode count and a room index below count / 2")
    if out is not None and out.suffix.lower() != ".mp4":
        raise ValueError("Choose an .mp4 output path")
    if split == "holdout":
        if draw or count != 1024:
            raise ValueError("The fixed holdout uses --index 0 and --count 1024")
        scenes, initial, goals, _ = held_out(count, layout)
    else:
        scenes, initial, goals, _ = sample(count, split, draw, layout=layout)
    index = 2 * room
    scene = scenes[index : index + 1]
    start = initial[index : index + 1]
    camera = torch.from_numpy(scene)
    recent = deque(maxlen=HOLD)
    timings = []
    frames = []
    previous = None
    stop_ticks = 0
    simulation = RemoteFlight(start, port, hz=HZ) if port else Flight(start, hz=HZ)
    with closing(simulation) as flight:
        state = flight.state
        for _ in range(240 if split == "holdout" else STEPS):
            rgb = render(camera, torch.from_numpy(state.copy()))[0].numpy()
            if out is not None:
                frames.append(rgb)
            begin = perf_counter_ns()
            cmd = pilot(rgb, state[0, 2:].copy(), previous)
            timings.append((perf_counter_ns() - begin) / 1e6)
            previous = cmd.normalized
            state = flight.step(cmd.attitude[None])
            recent.append(state[0].copy())
            collision = bool(contact(scene, flight.trace).any())
            stop_ticks = stop_ticks + 1 if cmd.stop >= 0.5 else 0
            if collision or stop_ticks >= HOLD:
                break

    if out is not None:
        _video(out, frames)
    tail = np.stack(recent)
    distances = {}
    hovered_at = None
    for colour, target in zip(COLORS, goals[index : index + 2], strict=True):
        distances[colour] = float(np.linalg.norm(tail[-1, :3] - target))
        if len(tail) == HOLD and arrived(tail, target[None]).all():
            hovered_at = colour
    return {
        "nearest_door": min(distances, key=distances.get),
        "distance_to_hover_point_m": {k: round(v, 4) for k, v in distances.items()},
        "hover_confirmed_at": hovered_at,
        "stop_confirmed": stop_ticks >= HOLD,
        "collision": collision,
        "hold_required_s": HOLD / HZ,
        "simulation_control_hz": HZ,
        "ticks": len(timings),
        "simulated_s": len(timings) / HZ,
        "pilot_mean_ms": round(float(np.mean(timings)), 4),
        "pilot_p95_ms": round(float(np.percentile(timings, 95)), 4),
    }


def main() -> None:
    """Load the language representation once, then fly and print terminal measurements."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--index", type=int, default=0, help="Match the room draw of aer.evaluate")
    parser.add_argument("--instruction", required=True)
    parser.add_argument(
        "--count", type=int, default=1024, help="Match the batch size of aer.evaluate"
    )
    parser.add_argument("--room", type=int, default=2, help="Zero-based room index")
    parser.add_argument(
        "--split",
        choices=("validation", "test", "shift", "final", "hard", "confirm", "repeat", "holdout"),
        default="validation",
    )
    parser.add_argument(
        "--layout",
        choices=("mixed", "wide", "tall", "slalom", "parallel", "routes", *LAYOUTS, *CONTROLS),
        default="mixed",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--text", type=Path, help="Text table for unbundled training weights")
    parser.add_argument("--encoder", type=Path, help="Local SigLIP files for uncached commands")
    parser.add_argument("--port", type=int, help="Optional local aer.bridge worker")
    parser.add_argument("--out", type=Path, help="First-person MP4 at simulated speed")
    args = parser.parse_args()
    torch.set_num_threads(1)
    pilot = Pilot(args.checkpoint, args.instruction, args.device, args.text, args.encoder)
    result = fly(
        pilot, args.room, args.split, args.out, args.port, args.layout, args.count, args.index
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
