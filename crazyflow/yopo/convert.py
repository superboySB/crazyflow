"""Convert YOPO-Simple checkpoints between .npz and .pth."""

import argparse
from pathlib import Path

from crazyflow.yopo import model


def main() -> None:
    """Convert weights and verify a lossless round trip."""
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if {args.source.suffix, args.destination.suffix} != {".pth", ".npz"}:
        parser.error("Expected a .pth source and .npz destination, or vice versa")
    params, stats = model.load(args.source)
    model.save(args.destination, params, stats)
    restored, buffers = model.load(args.destination)
    for original, reloaded in ((params, restored), (stats, buffers)):
        for name, tensor in original.items():
            np.testing.assert_array_equal(tensor, reloaded[name], err_msg=name)
    print(f"Verified {len(params)} parameters and {len(stats)} buffers in {args.destination}")


if __name__ == "__main__":
    main()
