"""Check stored scores with the Python standard library. No GPU or simulator needed."""

import argparse
import ast
import csv
import hashlib
import json
import struct
import zipfile
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def read_json(file):
    return json.loads(file.read_text(encoding="utf-8"))


def read_csv(file):
    with file.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check_hash(file, expected):
    if hashlib.sha256(file.read_bytes()).hexdigest() != expected:
        raise ValueError(f"unexpected checkpoint {file}")


def display(name, pairs):
    first, second, size = zip(*pairs, strict=True)
    diff = [(b - a) / n * 100 for a, b, n in pairs]
    print(
        f"{name:32} {sum(first):5} → {sum(second):5} / {sum(size):5}   {mean(diff):+6.2f} pp"
        f"   {sum(d > 0 for d in diff)}/{len(diff)} seeds improved"
    )


def balloon():
    root = ROOT / "balloon/results"
    for weight, groups in (
        ("0.25", ("small", "confirm", "repeat")),
        ("4", (".", "strong-a", "strong-b", "strong-c", "strong-d")),
    ):
        for head in (".", "readout"):
            label = "actor" if head == "." else "readout"
            repeats = []
            extra = []
            for i, folder in enumerate(groups):
                base = root / folder / head
                scores = read_json(base / "summary.json")["policies"]
                raw = read_csv(base / "episodes.csv")
                for model, row in scores.items():
                    episodes = [r for r in raw if r.get("name", r.get("policy")) == model]
                    ids = {(r.get("seed", r.get("eval_seed")), r["episode"]) for r in episodes}
                    assert len(ids) == len(episodes) == row["n"] == 512, base
                    assert (
                        sum(r["outcome"] in ("hit", "too_fast_contact") for r in episodes)
                        == row["hits"]
                    ), model
                pairs = [
                    (scores[f"{s}-base"]["hits"], scores[f"{s}-jepa"]["hits"], 512)
                    for s in (
                        range(42, 45),
                        range(45, 48),
                        range(48, 51),
                        range(51, 57),
                        range(57, 69),
                    )[i]
                ]
                if i == 0:
                    display(f"balloon {weight} {label} initial", pairs)
                elif i < 3:
                    repeats.extend(pairs)
                else:
                    extra.extend(pairs)
            display(f"balloon {weight} {label} 45-50", repeats)
            if extra:
                display(f"balloon {weight} {label} 51-68", extra)


def gap():
    root = ROOT / "gap"
    for condition in ("quick", "paired", "dropout"):
        rows = read_json(root / f"{condition}.json")
        if condition == "dropout":
            rows = rows["rows"]
        assert len(rows) == {"quick": 3, "paired": 15, "dropout": 30}[condition]
        values = {}
        for r in rows:
            seed, weight = r["seed"], r["weight"]
            suffix = f"hold{int(r['hold'])}" if "hold" in r else "success"
            path = root / "evidence" / condition / f"seed{seed}-weight{weight:g}-{suffix}.npy"
            data = read_vector(path.read_bytes(), str(path), "|b1", "?")
            assert len(data) == r["n"] and sum(data) == r["successes"]
            values[seed, weight, suffix] = data
        for r in rows:
            suffix = f"hold{int(r['hold'])}" if "hold" in r else "success"
            ref = values[r["seed"], 0, suffix]
            treatment = values[r["seed"], r["weight"], suffix]
            assert sum(a and not b for a, b in zip(treatment, ref, strict=True)) == r["wins"]
            assert sum(b and not a for a, b in zip(treatment, ref, strict=True)) == r["losses"]
        if condition == "paired":
            for weight in (1, 10):
                pairs = [
                    (sum(values[i, 0, "success"]), sum(values[i, weight, "success"]), 4096)
                    for i in range(821, 826)
                ]
                display(f"gap {weight}", pairs)


def yopo(weights):
    root = ROOT / "yopo/evidence"
    summary = read_json(root / "summary.json")
    for path in sorted(root.glob("flight-*.json")):
        flight = read_json(path)
        group = path.stem.removeprefix("flight-").replace("-", "-seed-")
        data = summary[group]["per_model"]
        for name, scores in data.items():
            outcomes = [r["results"][name]["sphere"] for r in flight["rows"]]
            assert len(outcomes) == scores["episodes"] == flight["episodes"]
            assert outcomes.count("success") == scores["envelope_success"]
            if weights and name != "source":
                check_hash(weights / "yopo" / f"{name}.npz", flight["sha256"][name])
        pairs = [
            (
                data[f"task-{s}"]["envelope_success"],
                data[f"jepa-{s}"]["envelope_success"],
                flight["episodes"],
            )
            for s in (3072, 3073, 3074)
        ]
        display(f"YOPO {group}", pairs)


def read_vector(raw, file, dtype, code):
    """Read only the one-dimensional scalar arrays used by these two experiment logs."""
    if raw[:8] != b"\x93NUMPY\x01\x00":
        raise ValueError(f"Expected NPY v1: {file}")
    offset = 10 + int.from_bytes(raw[8:10], "little")
    header = ast.literal_eval(raw[10:offset].decode("ascii"))
    assert header["descr"] == dtype and len(header["shape"]) == 1
    return struct.unpack(f"<{header['shape'][0]}{code}", raw[offset:])


def read_outcome(archive, file):
    return read_vector(archive.read(file), file, "<i4", "i")


def check_outcomes(root, runs):
    codes = ["timeout", "success", "collision", "unstable", "invalid"]
    reference = dict(sun="confirm", weak="confirm", aligned="confirm")
    reference.update({"aligned-low": "confirm", "sun-check": "replica"})
    with zipfile.ZipFile(root / "episodes.npz") as archive:
        for row in runs:
            group, name = row["group"], row["model"]
            data = read_outcome(archive, f"{group}/{name}/outcome.npy")
            assert len(data) == int(row["episodes"]) and set(data) <= set(range(5))
            for idx, code in enumerate(codes):
                assert data.count(idx) == int(row[code]), (name, code)
            if row["variant"] == "teacher":
                continue
            path = f"{reference.get(group, group)}/{row['teacher']}-{row['seed']}-bc/outcome.npy"
            base = read_outcome(archive, path)
            pairs = list(zip(data, base, strict=True))
            assert sum(a == 1 and b != 1 for a, b in pairs) == int(row["wins"])
            assert sum(a != 1 and b == 1 for a, b in pairs) == int(row["losses"])


def tof(weights):
    root = ROOT / "tof/evidence"
    runs = read_csv(root / "runs.csv")
    for r in runs:
        if weights and r["variant"] != "teacher":
            check_hash(weights / "tof" / r["group"] / (r["model"] + ".npz"), r["model_sha256"])
    check_outcomes(root, runs)
    assert len(runs) == 230
    full = read_csv(root / "full-probe.csv")
    assert len(full) == 226
    assert {(r["group"], r["model"]) for r in full} == {
        (r["group"], r["model"]) for r in runs if r["variant"] != "teacher"
    }
    for arm in ("intact", "sadl"):
        matches = []
        for seed in range(31, 37):
            ref = next(
                r for r in runs if r["model"] == f"ppo-{seed}-bc" and r["group"] == "replica"
            )
            aux = next(
                r for r in runs if r["model"] == f"ppo-{seed}-{arm}" and r["group"] == "sun-check"
            )
            a, b = int(ref["success"]), int(aux["success"])
            assert b - a == int(aux["wins"]) - int(aux["losses"])
            assert ref["episodes"] == aux["episodes"] == "2048"
            matches.append((a, b, 2048))
        display(f"ToF sun-check ppo {arm}", matches)
    for group, teacher in [
        ("confirm", "ppo"),
        ("confirm", "appo"),
        ("replica", "ppo"),
        ("small", "ppo"),
        ("small", "appo"),
    ]:
        subset = [r for r in runs if r["group"] == group and r["teacher"] == teacher]
        lookup = {(r["seed"], r["variant"]): int(r["success"]) for r in subset}
        pairs = []
        for r in subset:
            if r["variant"] != "jepa":
                continue
            a, b = lookup[r["seed"], "bc"], int(r["success"])
            assert b - a == int(r["wins"]) - int(r["losses"])
            pairs.append((a, b, int(r["episodes"])))
        assert len(pairs) == (12 if group == "replica" else 6)
        display(f"ToF {group} {teacher}", pairs)


def main():
    if not __debug__:
        raise RuntimeError("omit -O to run the integrity checks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, help="Optional local jepa-weights directory")
    args = parser.parse_args()
    balloon()
    gap()
    yopo(args.weights)
    tof(args.weights)


if __name__ == "__main__":
    main()
