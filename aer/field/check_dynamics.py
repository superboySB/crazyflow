"""Compare two Crazyflow checkouts under the same pinned ScaleNav controller on CPU."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def _response(target: str) -> None:
    """Run in a fresh Python process whose working directory selects the airframe."""
    from scale_nav.flight import Flight

    import crazyflow

    if Path(crazyflow.__file__).resolve().parent != Path.cwd() / "crazyflow":
        raise RuntimeError(f"Unexpected Crazyflow import: {crazyflow.__file__}")
    flight = Flight("cpu")
    starts = [
        [0, 0, 0.35, 0],
        [1, -2, 1.2, np.pi / 2],
        [-3, 2, 1.8, -np.pi / 2],
        [2, 1, 1.6, 3.10],
        [-1, -1, 1.4, -3.10],
    ]
    rng = np.random.default_rng(7285978)
    actions = rng.uniform(-1, 1, (len(starts), 48, 3)) * [0.18, 0.065, 0.26]
    actions[:, :4] = [[0, 0, 0], [0.18, 0.065, 0.26], [-0.18, -0.065, -0.26], [0, 0, 0]]
    paths, states = [], []
    for pose, commands in zip(starts, actions, strict=True):
        flight.reset(pose)
        for action in commands:
            paths.append(flight.step(action))
            data = flight.sim.data
            s, c = data.states, data.controls
            state = (s.pos, s.quat, s.vel, s.ang_vel, s.rotor_vel, c.attitude.cmd, c.rotor_vel)
            states.append(np.concatenate([np.asarray(part[0, 0]) for part in state]))
    np.savez(target, xyz_yaw=np.concatenate(paths), state_and_control=states)


def main() -> None:
    """Verify every physics pose and each action's terminal state and setpoints."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dani", type=Path, help="Extracted dani resources and Crazyflow package")
    args = parser.parse_args()
    command = "import sys; from aer.field.check_dynamics import _response; _response(sys.argv[1])"
    with TemporaryDirectory() as tmp:
        for name, root in [("nav", Path.cwd()), ("dani", args.dani.resolve())]:
            subprocess.run(
                [sys.executable, "-c", command, f"{tmp}/{name}.npz"], cwd=root, check=True
            )
        with np.load(f"{tmp}/nav.npz") as nav, np.load(f"{tmp}/dani.npz") as ref:
            for key, rows in [("xyz_yaw", 30000), ("state_and_control", 240)]:
                a, b = nav[key], ref[key]
                if a.shape[0] != rows or not np.isfinite(a).all():
                    raise ValueError(f"Invalid trace: {key}")
                np.testing.assert_array_equal(a, b, strict=True)
                print(f"{key}: {len(a)} rows, max absolute difference {np.max(np.abs(a - b))}")


if __name__ == "__main__":
    main()
