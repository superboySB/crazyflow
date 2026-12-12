"""Check paired outcomes and frozen encoders in the bundled balloon experiments."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "results"


def outcomes(folder: Path, readout: bool) -> dict[str, set[tuple[int, int]]]:
    """Validate full episode coverage before counting the two contact outcomes."""
    metadata = json.loads((folder / "summary.json").read_text())
    expected = {(seed, i) for seed in metadata["eval_seeds"] for i in range(256)}
    episodes = defaultdict(dict)
    key, scene = ("name", "seed") if readout else ("policy", "eval_seed")
    with (folder / "episodes.csv").open() as f:
        for row in csv.DictReader(f):
            i = int(row[scene]), int(row["episode"])
            trials = episodes[row[key]]
            assert i not in trials
            trials[i] = row["outcome"]
    assert episodes.keys() == metadata["policies"].keys()
    hits = {}
    for name, records in episodes.items():
        assert records.keys() == expected
        hits[name] = {i for i, value in records.items() if value in ("hit", "too_fast_contact")}
        assert len(hits[name]) == metadata["policies"][name]["hits"]
    return hits


def check_group(folder: Path, weight: float) -> None:
    """Recompute paired counts and check that the fitted action heads use frozen features."""
    original = json.loads((folder / "summary.json").read_text())
    transfer = json.loads((folder / "readout/summary.json").read_text())
    assert transfer["eval_seeds"] == original["eval_seeds"]
    assert [transfer["fit_seed"], transfer["test_seed"]] == original["probe_seeds"]
    assert len(set(original["eval_seeds"] + original["probe_seeds"])) == 4
    hits = outcomes(folder, False)
    refit = outcomes(folder / "readout", True)
    assert set(hits) == set(refit) | {"policy"}
    for name in refit:
        policy = Path("policies") / f"{name}.npz"
        with np.load(folder / policy) as pre, np.load(folder / "readout" / policy) as post:
            for layer in ("0_w", "0_b", "1_w", "1_b"):
                np.testing.assert_array_equal(pre[layer], post[layer])
            assert not np.array_equal(pre["2_w"], post["2_w"])
            meta = json.loads(str(pre["metadata"]))
            after = json.loads(str(post["metadata"]))
            assert meta["seed"] == after["seed"] == int(name.split("-")[0])
            assert meta["iterations"] == after["iterations"] == 200
            assert (
                meta["jepa_weight"]
                == after["jepa_weight"]
                == (weight if name.endswith("jepa") else 0.0)
            )
            assert after["readout"]["fit_seed"] == transfer["fit_seed"]
    for seed, pair in original["paired"].items():
        base, aux = seed + "-base", seed + "-jepa"
        assert len(hits[base] - hits[aux]) == pair["base_only"]
        assert len(hits[aux] - hits[base]) == pair["jepa_only"]
        print(weight, seed, len(hits[base]), len(hits[aux]), len(refit[base]), len(refit[aux]))


def first_step(path: Path) -> list:
    """Read the task and trajectory prediction losses at the first update."""
    with path.open() as f:
        return [v[1:3] for v in json.loads(f.readline())["values"]]


def main() -> None:
    """Audit every reported seed and checkpoint without retraining."""
    print("weight seed base jepa base_refit jepa_refit")
    for folder in ("small", "confirm", "repeat"):
        check_group(ROOT / folder, 0.25)
    for folder in (".", "strong-a", "strong-b", "strong-c", "strong-d"):
        check_group(ROOT / folder, 4.0)
    first = first_step(ROOT / "strong-train.jsonl")
    paired = first_step(ROOT / "confirm/train.jsonl") + first_step(ROOT / "repeat/train.jsonl")
    assert paired[::2] == first == paired[1::2]
    assert first_step(ROOT / "train.jsonl") == first_step(ROOT / "small/train.jsonl")
    for folder in ("strong-c", "strong-d"):
        extra = first_step(ROOT / folder / "train.jsonl")
        assert extra[::2] == extra[1::2]


if __name__ == "__main__":
    main()
