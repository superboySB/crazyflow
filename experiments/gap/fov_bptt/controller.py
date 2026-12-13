"""NumPy-only recurrent control for simulated native RGB with an 87 by 58 degree sensor."""

import argparse
import json
from pathlib import Path

import numpy as np

from zuanfeng import deploy

HERE = Path(__file__).resolve().parent
DEFAULT = HERE / "pilot/1801-bptt.npz"
EXAMPLE = HERE.parent / "fov_native/d455/example.npz"
WINDOW = (slice(138, 342), slice(145, 495))


class Controller(deploy.RGBPolicy):
    """One controller per native RGB stream. Reset before the next independent flight."""

    def __init__(self, policy: str | Path = DEFAULT) -> None:
        """Load a single fixed high-roll expert."""
        super().__init__(policy)
        if self.control != "attitude80":
            raise ValueError("Expected a single attitude80 actor")

    def predict(self, rgb: np.ndarray, roll: float, pitch: float) -> np.ndarray:
        """Accept full or pre-cropped uint8 RGB. Angles are measured in radians."""
        image = np.asarray(rgb)
        if image.shape == (480, 640, 3):
            image = image[WINDOW]
        if image.shape != (204, 350, 3) or image.dtype != np.uint8:
            raise ValueError("Expected a uint8 RGB ROI (204,350,3) or frame (480,640,3)")
        canvas = np.zeros((480, 640, 3), np.uint8)
        canvas[WINDOW] = image
        return super().predict(canvas, roll, pitch)


def replay(controller: Controller, images: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """Infer commands for one recorded flight, resetting the controller on entry."""
    if angles.shape != (len(images), 2) or len(images) == 0:
        raise ValueError("Expected T images and a T x 2 roll, pitch array for T>0")
    controller.reset()
    return np.stack(
        [controller.predict(frame, *rp) for frame, rp in zip(images, angles, strict=True)]
    )


def main() -> None:
    """Replay an NPZ stream. This does not resimulate the consequences of new commands."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policy", type=Path, default=DEFAULT)
    p.add_argument(
        "--input",
        type=Path,
        default=EXAMPLE,
        help="One flight containing roi or rgb, plus angles in rad",
    )
    p.add_argument("--output", type=Path, help="Optional new NPZ with inferred commands")
    a = p.parse_args()
    actor = Controller(a.policy)
    with np.load(a.input, allow_pickle=False) as f:
        actions = replay(actor, f["roi" if "roi" in f else "rgb"], f["angles"])
    if a.output:
        with a.output.open("xb") as dst:
            np.savez_compressed(dst, actions=actions)
    print(
        json.dumps(
            {"policy": a.policy.name, "shape": list(actions.shape), "commands": actions.tolist()},
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
