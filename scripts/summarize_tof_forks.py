"""Audit two training seeds and compute paired flight intervals, clustered by scene."""

import argparse
import json
from pathlib import Path

from scripts.summarize_tof_transition import DRAWS, SEED, digest, held_data, read, stats

CORE = ["bc", "jepa", "jepa-static", "jepa-no-action", "jepa-copy"]
PRIMARY = CORE + ["jepa-best", "bc-best", "jepa-base", "bc-base", "prior-jepa", "prior-bc"]
PAIRS = [
    ("jepa", "bc"),
    ("jepa", "jepa-static"),
    ("jepa-static", "bc"),
    ("jepa", "jepa-no-action"),
    ("jepa", "jepa-copy"),
]
EXTRA = [
    ("jepa-best", "bc-best"),
    ("jepa", "jepa-base"),
    ("bc", "bc-base"),
    ("jepa", "prior-jepa"),
    ("bc", "prior-bc"),
    ("jepa-base", "bc-base"),
]


def metrics(rows, primary=False):
    names, pairs = (PRIMARY, PAIRS + EXTRA) if primary else (CORE, PAIRS)
    blocked = {}
    for scene, row in rows.items():
        blocked[scene] = {
            key: "".join(a for a, b in zip(series, row["blocked"], strict=True) if b == "1")
            for key, series in row.items()
        }
    return {"all": stats(rows, names, pairs), "blocked": stats(blocked, names, pairs)}


def pooled(rows, repeat):
    # Keep both seeds in one scene cluster. They use the exact same routes.
    return {
        name: {key: row[key] + repeat[name][key] for key in ["blocked", *CORE]}
        for name, row in rows.items()
    }


def read_batch(root, keys):
    lock = read(root / "freeze.json")
    path = root / "secondary"
    info = read(path / "summary.json")["manifest"]
    rows, hashes = held_data(path, keys, 45, 48)
    if info["dev"] or info["seed"] != lock["test_seed"] or hashes != lock["hashes"]:
        raise ValueError("Unexpected test protocol or changed policy")
    return {"freeze": lock, "rows": rows, "routes_sha256": info["routes_sha256"]}


def build(root):
    primary = read_batch(root, PRIMARY)
    repeat = read_batch(root / "repeat", CORE)
    keylist = list(primary["freeze"]["dev"]["trials"])
    dev, hashes = held_data(root / "development", keylist, 10, 64)
    if hashes != {k: primary["freeze"]["dev"]["trials"][k]["sha256"] for k in keylist}:
        raise ValueError("Development checkpoint changed")
    return {
        "primary": primary,
        "repeat": repeat,
        "development": dev,
        "action_probe": read(root / "probe.json"),
        "bootstrap": {"unit": "scene", "draws": DRAWS, "seed": SEED},
        "metrics": {
            "primary": metrics(primary["rows"], True),
            "repeat": metrics(repeat["rows"]),
            "pooled": metrics(pooled(primary["rows"], repeat["rows"])),
        },
    }


def check_selection(lock, dev):
    trials = lock["dev"]["trials"]
    if len(lock["grid"]) != 16 or len(trials) != 32:
        raise ValueError("Unexpected search budget")

    def score(mode, i):
        key = f"{mode}-{i}"
        series = "".join(row[key] for row in dev.values())
        observed = [series.count(code) for code in "RCT"]
        total = trials[key]["all"]
        if (
            observed != [total["reached"], total["collisions"], total["timeouts"]]
            or sum(observed) != 1280
        ):
            raise ValueError("Inconsistent development outcomes")
        return observed[0] - 0.6 * observed[1]

    shared = max(range(16), key=lambda i: score("bc", i) + score("jepa", i))
    if shared != lock["shared"]:
        raise ValueError("Did not freeze joint development winner")
    for k in ("bc", "jepa"):
        own = max(range(16), key=lambda i: score(k, i))
        if (
            own != lock["own"][k]
            or lock["hashes"][k] != trials[f"{k}-{shared}"]["sha256"]
            or lock["hashes"][k + "-best"] != trials[f"{k}-{own}"]["sha256"]
        ):
            raise ValueError("Mismatched policy selection")


def verify(report, assets):
    primary, repeat = report["primary"], report["repeat"]
    lock = primary["freeze"]
    train = set(lock["base"]["train"]["names"])
    dev = set(lock["base"]["dev"]["names"])
    held = set(primary["rows"])
    if (
        len(train) != 27
        or len(dev) != 10
        or len(held) != 45
        or train & dev
        or held & (train | dev)
        or dev != set(report["development"])
        or held != set(repeat["rows"])
        or lock["dev"]["manifest"]["seed"] != 20390122
        or not lock["dev"]["manifest"]["dev"]
        or any(row["blocked"] != "0" * 64 + "1" * 64 for row in report["development"].values())
        or primary["routes_sha256"] != repeat["routes_sha256"]
        or report["bootstrap"] != {"unit": "scene", "draws": DRAWS, "seed": SEED}
    ):
        raise ValueError("Split, replay or bootstrap mismatch")
    if (
        lock["base"]["steps"] != 6000
        or lock["fit"]["steps"] != 3000
        or set(lock["fit"]["data"]["names"]) != train
    ):
        raise ValueError("Unexpected training data or budget")
    probe = report["action_probe"]
    if (
        set(probe["data"]["names"]) != dev
        or probe["sha256"] != lock["hashes"]["jepa"]
        or probe["valid"] != probe["data"]["samples"] * 11 - probe["data"]["invalid"]
        or set(probe["mse"]) != {"command", "shift", "zero", "copy"}
        or probe["data"]["behavior_sha256"] != lock["fit"]["data"]["behavior_sha256"]
        or lock["fit"]["data"]["behavior_sha256"]
        != [lock["hashes"]["prior-jepa"], lock["hashes"]["prior-bc"]]
    ):
        raise ValueError("Action-probe split, intervention or policy mismatch")
    check_selection(lock, report["development"])
    for batch, seed, keys in [(primary, 1592, PRIMARY), (repeat, 2617, CORE)]:
        record = batch["freeze"]
        if (
            record["base"] != dict(lock["base"], seed=seed)
            or record["fit"] != lock["fit"]
            or record["shared"] != lock["shared"]
            or record["test_seed"] != 20400122
            or record["pairs"] != 48
            or set(record["hashes"]) != set(keys)
            or any(row["blocked"] != "0" * 48 + "1" * 48 for row in batch["rows"].values())
        ):
            raise ValueError("Unequal budgets, seeds or routes")
    for key, file in [("bc", "supervised"), ("jepa", "transition")]:
        if digest(assets / f"{file}-paired.pt") != lock["hashes"][key]:
            raise ValueError("Published weights mismatch")
    expected = {
        "primary": metrics(primary["rows"], True),
        "repeat": metrics(repeat["rows"]),
        "pooled": metrics(pooled(primary["rows"], repeat["rows"])),
    }
    if expected != report["metrics"]:
        raise ValueError("Flight results mismatch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/dec21/tof"))
    parser.add_argument("--assets", type=Path, default=Path("assets/tof"))
    parser.add_argument("--output", type=Path, default=Path("reports/tof_forks.json"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    data = read(args.output) if args.verify else build(args.root)
    verify(data, args.assets)
    if not args.verify:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(json.dumps(data, indent=1, allow_nan=False) + "\n")
    print("Verified", args.output, digest(args.output))
