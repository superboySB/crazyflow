"""Run paired development or blind evaluations and regenerate their CSVs from logged episodes."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from . import direct_eval as ev
from . import physics as ph

DEV = 28190
TEST = (729173, 828631)
ADAPT = (443029, 613651)
ROOT = Path("assets/paper")
META = ("model", "style", "mode", "seed", "path", "count", "speed", "stress")
TEXT = {"suite", "model", "style", "mode", "path"}


def read(path):
    def parse(k, x):
        if k in TEXT:
            return x
        try:
            return int(x)
        except ValueError:
            return float(x)

    with path.open(newline="") as f:
        return [{k: parse(k, x) for k, x in r.items()} for r in csv.DictReader(f)]


def aggregate(rows, pooled=False):
    keys = tuple(k for k in ("suite", *META) if not (pooled and k == "seed"))
    groups = defaultdict(list)
    observed = set()
    for r in rows:
        k = tuple(r[key] for key in keys)
        unique = k + (r["seed"], r["episode"])
        if unique in observed:
            raise ValueError("duplicate flight")
        groups[k].append(r)
        observed.add(unique)
    return [{**dict(zip(keys, k)), **ev.summarize(v)} for k, v in groups.items()]


def tables(rows, out):
    out.mkdir(exist_ok=True, parents=True)
    ev.write_csv(out / "summary.csv", aggregate(rows))
    ev.write_csv(out / "pooled.csv", aggregate(rows, True))


def plan(split, selected):
    if split == "dev":
        for seed in [DEV]:
            yield "dev-map", seed, ["--count", "5", "10", "15", "20"]
            yield "dev-speed", seed, ["--count", "20", "--speed", "8", "12"]
    elif split == "map":
        for seed in TEST:
            yield "map", seed, ["--count", "5", "10", "15", "20"]
            yield "speed", seed, ["--count", "20", "--speed", "8", "12"]
    elif split == "adapt":
        for seed in ADAPT:
            for path in ("stop", "eight"):
                yield (
                    "adapt-" + path,
                    seed,
                    ["--count", "15", "--seconds", "30", "--stress", "1.5", "--path", path],
                )
    elif split == "transfer":
        for seed in TEST:
            for path in ("stop", "eight", "climb"):
                yield (
                    path,
                    seed,
                    ["--count", "15", "--seconds", "30", "--stress", "1.5", "--path", path],
                )
    elif split in ("style", "cut"):
        for seed in TEST:
            args = ["--path", "random", "--count", "0", "--seconds", "12"]
            if split == "cut":
                args.extend(["--follow", str(selected), "--cut", "2"])
            yield split, seed, args


def evaluate(split, models, out, follow=None, episodes=64):
    out.mkdir(parents=True, exist_ok=False)
    records = []
    for suite, seed, options in plan(split, follow):
        folder = out / f"{suite}-{seed}"
        ev.main(
            [
                *map(str, models),
                "--seed",
                str(seed),
                "--episodes",
                str(episodes),
                "--out",
                str(folder),
                *options,
                "--save",
                "0",
            ]
        )
        records.extend(dict(suite=suite, **r) for r in read(folder / "episodes.csv"))
    return records


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--split",
        nargs="+",
        choices=["dev", "map", "transfer", "style", "cut", "adapt"],
        default=["map", "transfer", "style", "cut", "adapt"],
    )
    ap.add_argument("--protocol", type=Path, default=ROOT / "protocol.json")
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument(
        "--summarize", type=Path, help="reuse the combined episodes.csv instead of flying"
    )
    a = ap.parse_args()
    if a.summarize:
        return tables(read(a.summarize), a.out)
    cfg = json.loads(a.protocol.read_text())
    root = a.protocol.parent
    if cfg["physics"] != ev.digest(ph.PARAM_FILE):
        ap.error("airframe differs from the frozen protocol")
    if len(set(a.split)) != len(a.split):
        ap.error("duplicate split")
    required = {k for split in a.split for k in cfg[split]} | {cfg["selected"], cfg["follow"]}
    if not required <= cfg["weights"].keys():
        ap.error("missing weight digests for selected models")
    for key, digest in cfg["weights"].items():
        if ev.digest(root / key) != digest:
            ap.error(f"weight changed: {key}")
    rows = []
    a.out.mkdir(parents=True, exist_ok=False)
    for split in a.split:
        models = [root / k for k in cfg[split]]
        rows.extend(evaluate(split, models, a.out / split, root / cfg["follow"], a.episodes))
        ev.write_csv(a.out / "episodes.csv", rows)
        tables(rows, a.out)


if __name__ == "__main__":
    main()
