"""Recompute the YOPO speed tables from the recorded GPU-synchronized windows."""

import csv
import json
import math
from pathlib import Path
from statistics import median, quantiles

ROOT = Path(__file__).resolve().parent


def read_csv(filename):
    with (ROOT / filename).open(newline="") as f:
        return list(csv.DictReader(f))


def check(actual, expected, label):
    if isinstance(expected, dict):
        if expected.keys() != actual.keys():
            raise ValueError(f"{label} fields disagree")
        for key, value in expected.items():
            check(actual[key], value, f"{label}.{key}")
    elif isinstance(expected, list):
        for a, b in zip(actual, expected, strict=True):
            check(a, b, label)
    elif isinstance(expected, float):
        if not math.isclose(float(actual), expected, rel_tol=1e-10):
            raise ValueError(f"{label} got {actual}, expected {expected}")
    elif actual != expected:
        raise ValueError(f"{label} got {actual}, expected {expected}")


def windows(name, engine, batch, steps):
    lines = (ROOT / f"{name}-{engine}.jsonl").read_text().splitlines()
    events = [json.loads(line) for line in lines]
    blocks = [r for r in events if r.get("batch") == batch and "step" in r]
    check(
        [r["step"] for r in blocks],
        list(range(steps, 32000 // batch + 1, steps)),
        engine,
    )
    for r in blocks:
        if not math.isfinite(r["seconds"]) or r["seconds"] <= 0:
            raise ValueError("Invalid duration")
        check(r["rate"], steps * batch / r["seconds"], engine)
    return blocks[1:]  # First block of each batch size warms up the trainer.


def summarize(pairs, samples, jax_steps, torch_steps, default):
    def stats(engine, steps):
        durations = [p[engine] for p in pairs]
        return {
            "samples_per_second": len(pairs) * samples / sum(durations),
            "ms_per_update": 1000 * sum(durations) / (steps * len(pairs)),
            "median_samples_per_second": median(samples / t for t in durations),
        }

    ratios = [t / j for j, t, _ in pairs]
    jax_seconds = sum(j for j, _, _ in pairs)
    torch_seconds = sum(t for _, t, _ in pairs)
    result = {
        "pairs": len(pairs),
        "jax": stats(0, jax_steps),
        "torch": stats(1, torch_steps),
        "ratio": torch_seconds / jax_seconds,
        "median_ratio": median(ratios),
        "wins": sum(x > 1 for x in ratios),
        "iqr": quantiles(ratios, n=4, method="inclusive")[::2],
    }
    if default:
        result.update(
            samples=len(pairs) * samples,
            jax_seconds=jax_seconds,
            torch_seconds=torch_seconds,
            time_saved_percent=100 * (1 - jax_seconds / torch_seconds),
        )
    return result


def verify(name, batch, background):
    default = name == "default"
    samples = 100 * batch
    torch_steps = 200 if default else 100
    jax = windows(name, "jax", batch, 100)
    torch = windows(name, "torch", samples // torch_steps, torch_steps)
    rows = [r for r in read_csv(f"{name}.csv") if int(r.get("batch", batch)) == batch]
    pairs = []
    previous = 0
    for i, (a, b, row) in enumerate(zip(jax, torch, rows, strict=True)):
        # Reconstruct both time intervals in execution order. The first trainer alternates.
        observed = []
        for r in (a, b) if i % 2 == 0 else (b, a):
            start = r["wall"] - r["seconds"]
            if start < previous - 0.0001:
                raise ValueError("Training windows overlap or executed out of order")
            previous = r["wall"]
            observed.extend(
                (group, count)
                for t, group, count in background
                if start <= t <= previous
            )
        counts = [count for _, count in observed]
        stable = len(set(observed)) == 1
        for engine, r in (("jax", a), ("torch", b)):
            key = f"{engine}_end_step" if default else "end_step"
            check(int(row[key]), r["step"], key)
            check(row[f"{engine}_seconds"], r["seconds"], engine)
            check(row[f"{engine}_samples_s"], r["rate"], engine)
        check(row["ratio"], b["seconds"] / a["seconds"], "speedup")
        check(row["stable_gpu_processes"], str(stable), "background")
        check(int(row["other_pid_count_min"]), min(counts), "min count")
        check(int(row["other_pid_count_max"]), max(counts), "max count")
        if not default:
            check(row["isolated_gpu"], str(max(counts) == 0), "isolated")
        pairs.append((a["seconds"], b["seconds"], stable))

    reference = json.loads((ROOT / f"{name}.json").read_text())
    if not default:
        reference = reference[str(batch)]
    for label, subset in (
        ("all", pairs),
        ("same_gpu_processes", [p for p in pairs if p[2]]),
    ):
        s = summarize(subset, samples, 100, torch_steps, default)
        check(reference[label], s, f"{name}.{batch}.{label}")
        print(
            f"{name} {batch} {label} | {len(subset)} pairs | "
            f"JAX {s['jax']['samples_per_second']:.1f} vs Torch "
            f"{s['torch']['samples_per_second']:.1f} samples/s | {s['ratio'] - 1:+.1%}"
        )


if __name__ == "__main__":
    background = [
        (float(r["wall"]), r["set_id"], int(r["count"]))
        for r in read_csv("background.csv")
    ]
    for case, size in (("default", 32), ("matched", 16), ("matched", 32)):
        verify(case, size, background)
