"""Diagnostic only: fly matched draws from familiar layouts on seen and unseen rooms."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from aer.holdout import COUNT, SEED
from aer.novelty import collect, digest
from aer.task import sample

NAMES = ("seen-wide", "fresh-wide", "seen-slalom", "fresh-slalom")
FIELDS = ("scene", "initial", "goal", "instruction")


def prepare(data: Path, out: Path) -> None:
    """Keep active cabinets and complete pairs, without selecting on any policy outcome."""
    out.mkdir(parents=True, exist_ok=True)
    groups, _ = collect(data)
    train = {r.tobytes() for rooms in groups["train"].values() for r in rooms}
    valid = {r.tobytes() for rooms in groups["validation"].values() for r in rooms}
    plan = {}
    for name in NAMES:
        which, layout = name.split("-")
        seen = which == "seen"
        folder = data / ("reach" if layout == "wide" else "double")
        chunks = []
        for i in range(2):
            cases = sample(
                COUNT,
                "train" if seen else "validation",
                i if seen else SEED + 100 + i,
                layout=layout,
            )
            room, state, _, cmd = cases
            keep = room[::2, 12] > 0
            if seen:
                with np.load(folder / f"train-{i:03d}.npz") as raw:
                    present = {
                        (r.tobytes(), s.tobytes(), int(c))
                        for r, s, c in zip(
                            raw["scene"],
                            raw["trajectory"][:, 0, :12],
                            raw["instruction"],
                            strict=True,
                        )
                    }
                matches = [
                    (r.tobytes(), s.tobytes(), int(c)) in present
                    for r, s, c in zip(room, state, cmd, strict=True)
                ]
                keep &= np.asarray(matches).reshape(-1, 2).all(1)
            chunks.append([v[keep.repeat(2)] for v in cases])
        arrays = [np.concatenate(a)[:COUNT] for a in zip(*chunks, strict=True)]
        # The same non-training phrasing as in the structural test for both groups.
        arrays[-1] = 12 + arrays[-1] % 2
        rooms = set(map(bytes, arrays[0]))
        if (
            len(rooms) != COUNT // 2
            or rooms & valid
            or (len(rooms & train) != (COUNT // 2 if seen else 0))
        ):
            raise ValueError(f"Invalid membership in {name}")
        plan[name] = dict(
            sha256=digest(*arrays),
            rooms=len(rooms),
            overlap_train=len(rooms & train),
            overlap_validation=0,
        )
        np.savez(out / (name + ".npz"), **dict(zip(FIELDS, arrays, strict=True)))
    (out / "membership.json").write_text(json.dumps(dict(layouts=plan), indent=2) + "\n")


def load(directory: Path, name: str) -> tuple[np.ndarray, ...]:
    """Load an immutable membership diagnostic, never a training source."""
    with np.load(directory / (name + ".npz")) as raw:
        return tuple(raw[key] for key in FIELDS)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    prepare(a.data, a.out)
