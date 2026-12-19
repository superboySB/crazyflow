"""Train the historical RGB, no-action BC with the mixed pilot's visual distribution."""

import argparse
from pathlib import Path

import torch

from . import train


class Matched:
    """Virtual 8:17 mixture of the exact same expert trajectories rendered twice."""

    def __init__(self, convex: torch.Tensor, concave: torch.Tensor) -> None:
        """Concatenate two views of the same commanded flights."""
        self.device = convex.device
        self.n = len(convex)
        self.inputs = torch.cat([convex, concave])

    def __len__(self) -> int:
        """Count the integer repetitions without copying the raw RGB."""
        return self.n * 25

    def __getitem__(self, index: slice | torch.Tensor) -> torch.Tensor:
        """Map the repeated mixture back to the compact feature tensor."""
        if isinstance(index, slice):
            index = torch.arange(len(self), device=self.device)[index]
        return self.inputs[index % self.n + (index >= 8 * self.n).long() * self.n]


def main() -> None:
    """Retain flight.train's original actor, loss, optimizer and checkpoint format."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(61, 66)))
    parser.add_argument("--steps", type=int, default=3920)
    parser.set_defaults(
        lr=0.001, batch=128, weight=0.003, no_history=True, no_prev=False, pixels=True
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.allow_tf32 = False
    x, a, y = train.data(args.root / "gc-rgb-train/teacher.npz", device, True)
    z, u, lbl = train.data(args.root / "shapes/demo-flights/teacher.npz", device, True)
    torch.testing.assert_close(a, u, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(y, lbl, atol=1e-6, rtol=1e-6)
    data = Matched(x, z), a.repeat(25, 1, 1), y.repeat(25, 1, 1)
    probe = train.data(args.root / "shapes/demo-pilot/teacher.npz", device, True)
    for seed in args.seeds:
        train.run(args, "bc", seed, data, probe)


if __name__ == "__main__":
    main()
