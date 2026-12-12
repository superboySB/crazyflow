"""Compare equal-budget control and frozen-encoder readout at lambda=4.

Read the shipped summaries using the standard library. Treat training seeds,
not episodes from the same scene pool, as the units in the paired intervals.
"""

import json
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

GROUPS = [
    (".", range(42, 45)),
    ("strong-a", range(45, 48)),
    ("strong-b", range(48, 51)),
    ("strong-c", range(51, 57)),
    ("strong-d", range(57, 69)),
]
# Two-sided 95% paired t intervals, indexed by sample size (df = n - 1).
CRITICAL = {6: 2.570582, 9: 2.306004, 12: 2.200985, 18: 2.109816, 27: 2.055529}


def gather(root):
    result = {}
    seen = set()
    for folder, seeds in GROUPS:
        base = root / folder
        original = json.loads((base / "summary.json").read_text())
        readout = json.loads((base / "readout/summary.json").read_text())
        test = original["eval_seeds"] + original["probe_seeds"]
        assert test == readout["eval_seeds"] + [readout["fit_seed"], readout["test_seed"]]
        assert len(set(test)) == 4 and not seen.intersection(test)
        seen.update(test)
        for seed in seeds:
            records = []
            for arm in ("base", "jepa"):
                key = f"{seed}-{arm}"
                a, b = original["policies"][key], readout["policies"][key]
                assert a["n"] == b["n"] == 512
                assert a["train_seed"] == seed and a["iteration"] == 200
                records.append(
                    (a["hits"], b["hits"], a["position_r2"], a["velocity_r2"], b["action_mse"])
                )
            result[seed] = records
    return result


def show(data, start, stop):
    n = stop - start + 1
    records = [data[s] for s in range(start, stop + 1)]
    for column, label in enumerate(
        ["actor", "readout", "position R2", "velocity R2", "action MSE"]
    ):
        a, b = zip(*[(x[column], y[column]) for x, y in records], strict=True)
        scale = 100 / 512 if column < 2 else 1
        delta = [(y - x) * scale for x, y in zip(a, b, strict=True)]
        wins = sum(x < 0 if column == 4 else x > 0 for x in delta)
        if column < 2:
            d = mean(delta)
            half = CRITICAL[n] * stdev(delta) / sqrt(n)
            comparison = (
                f"{sum(a):5} -> {sum(b):5} / {512 * n:5}  "
                f"{d:+.2f} pp [{d - half:+.2f}, {d + half:+.2f}]"
            )
        else:
            comparison = f"{mean(a):.6f} -> {mean(b):.6f}"
        print(f"{start}-{stop} {label:12} {wins:2}/{n:2} improved    {comparison}")


if __name__ == "__main__":
    data = gather(Path(__file__).resolve().parent / "results")
    for start, stop in [(45, 50), (42, 50), (51, 56), (57, 68), (51, 68), (42, 68)]:
        show(data, start, stop)
