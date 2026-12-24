"""Restrict alternate teacher demonstrations to the same successful scene/command pairs."""

import argparse
from pathlib import Path

import numpy as np


def select(a: dict, b: dict) -> tuple[list[int], list[int]]:
    """Align in the first bank's order, ignoring changes to state and control labels."""

    def keys(bank: dict) -> dict:
        index = {
            (s.tobytes(), int(c)): j
            for j, (s, c) in enumerate(zip(bank["scene"], bank["instruction"], strict=True))
        }
        if len(index) != len(bank["scene"]):
            raise ValueError("Duplicate room and command in a training batch")
        return index

    left, right = keys(a), keys(b)
    common = [k for k in left if k in right]
    if not common:
        raise ValueError("No matching training examples")
    return [left[k] for k in common], [right[k] for k in common]


def match(one: Path, two: Path, out: Path) -> None:
    """Write only aligned training examples. Validation remains in the original datasets."""
    files = sorted(p.name for p in one.glob("train-*.npz"))
    if not files or files != sorted(p.name for p in two.glob("train-*.npz")):
        raise ValueError("Expected two complete banks of teacher flights")
    for label in ("high", "loft"):
        (out / label).mkdir(parents=True, exist_ok=False)
    total = 0
    for file in files:
        with np.load(one / file) as a, np.load(two / file) as b:
            i, j = select(a, b)
            np.testing.assert_array_equal(a["trajectory"][i, 0, :12], b["trajectory"][j, 0, :12])
            for tag, bank, rows in (("high", a, i), ("loft", b, j)):
                np.savez(out / tag / file, **{k: bank[k][rows] for k in bank})
            total += len(i)
    print("matched", total)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("high", "loft", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    match(args.high, args.loft, args.out)
