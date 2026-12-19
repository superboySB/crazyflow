"""Audit trajectories and summarize paired comparisons with a room cluster bootstrap."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

POLICIES = (
    "direct",
    "old",
    "large",
    "bc",
    "jepa",
    "risk-bc",
    "risk-jepa",
    "escape-bc",
    "escape-jepa",
)
ASSETS = {
    "jepa": "transition.pt",
    "risk-bc": "supervised-risk.pt",
    "risk-jepa": "transition-risk.pt",
    "escape-bc": "supervised-recovery.pt",
    "escape-jepa": "transition-recovery.pt",
}
COMPARISONS = [
    *((k, "old") for k in POLICIES[2:]),
    ("jepa", "bc"),
    ("risk-jepa", "risk-bc"),
    ("escape-jepa", "escape-bc"),
    *((f"risk-{k}", k) for k in ("bc", "jepa")),
    *((f"escape-{k}", f"risk-{k}") for k in ("bc", "jepa")),
]
METRICS = ("reached", "collision", "timeout")
SEED, DRAWS = 20261221, 10000


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    return [json.loads(row) for row in path.read_text().splitlines()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def demo_data(root, old, hashes):
    from scripts.check_tof_foundation import paired, summarize

    by_policy = {}
    for label in POLICIES:
        path = {
            "direct": old / "direct",
            "old": old / "foundation",
            "large": root / "pure" / "foundation",
        }.get(label, root / (label + "-eval") / "transition")
        data = lines(path.with_suffix(".jsonl"))
        info = read(path.with_suffix(".json"))
        if (
            info["checkpoint_sha256"] != hashes[label]
            or info["policy"] != path.name
            or info["groups"] != summarize(data)
            or info["dynamics"] != "crazyflow_cf21b_500"
            or info["max_commands"] != 100
            or info["endpoint_radius_m"] != 0.75
            or len(data) != 280
            or len({r["episode"] for r in data}) != 280
            or any(r["policy"] != path.name for r in data)
        ):
            raise ValueError(f"Bad demonstration report {path}")
        by_policy[label] = data
        paired(by_policy["direct"], data)
    rooms = {}
    for i, r in enumerate(by_policy["direct"]):
        scene = r["scene"]
        row = rooms.setdefault(
            scene, {"split": r["split"], "blocked": "", **dict.fromkeys(POLICIES, "")}
        )
        if r["split"] != row["split"]:
            raise ValueError("Mixed scene")
        row["blocked"] += str(int(r["line_blocked"]))
        for label in POLICIES:
            row[label] += {"reached": "R", "collision": "C", "timeout": "T", "stalled": "T"}[
                by_policy[label][i]["termination"]
            ]
    return rooms


def held_data(root, keys=POLICIES, scenes=45, count=16):
    width = 2 * count
    total = width * scenes
    info = read(root / "summary.json")
    rows = lines(root / "rooms.jsonl")
    names = info["manifest"]["names"]
    if (
        len(set(names)) != scenes
        or len(names) != scenes
        or info["manifest"]["pairs_per_class"] != count
        or len(rows) != total * len(keys)
    ):
        raise ValueError("Incomplete room evaluation")
    rooms = {name: {"blocked": "0" * count + "1" * count} for name in names}
    for key in keys:
        part = [r for r in rows if r["policy"] == key]
        if len(part) != total:
            raise ValueError(key)
        for i, r in enumerate(part):
            scene = names[i // width]
            slot = i % width
            if (
                r["scene"] != scene
                or r["id"] != slot
                or r["blocked"] != (slot >= count)
                or r["reached"]
                and r["collision"]
                or not 1 <= r["steps"] <= 100
                or not (r["reached"] or r["collision"])
                and r["steps"] != 100
            ):
                raise ValueError("Unpaired or invalid flight record")
            out = "R" if r["reached"] else "C" if r["collision"] else "T"
            rooms[scene][key] = rooms[scene].get(key, "") + out
        for subset, blocked in (("all", None), ("blocked", True), ("clear", False)):
            expected = info["trials"][key][subset]
            keep = [r for r in part if blocked is None or r["blocked"] == blocked]
            counts = [len(keep), sum(r["reached"] for r in keep), sum(r["collision"] for r in keep)]
            if counts + [counts[0] - counts[1] - counts[2]] != [
                expected[k] for k in ("n", "reached", "collisions", "timeouts")
            ]:
                raise ValueError("Inconsistent held-out summary")
    return rooms, {k: info["trials"][k]["sha256"] for k in keys}


def stats(rooms, keys=POLICIES, comparisons=COMPARISONS):
    """Use identical resampled rooms and their actual episode denominators for all policies."""
    n = len(rooms)
    size = np.empty(n, dtype=int)
    counts = np.empty((n, len(keys), 3), int)
    blocked = np.zeros_like(counts)
    for i, scene in enumerate(sorted(rooms)):
        row = rooms[scene]
        size[i] = len(row["blocked"])
        if not size[i] or set(row["blocked"]) - set("01"):
            raise ValueError("Bad block mask")
        for j, k in enumerate(keys):
            outcomes = row[k]
            if len(outcomes) != size[i] or set(outcomes) - set("RCT"):
                raise ValueError(f"Missing outcomes {scene} {k}")
            counts[i, j] = [outcomes.count(ch) for ch in "RCT"]
            subset = "".join(outcomes[a] for a, b in enumerate(row["blocked"]) if b == "1")
            blocked[i, j] = [subset.count(ch) for ch in "RCT"]
    if np.any(blocked.sum(2) != blocked.sum(2)[:, 0, None]):
        raise ValueError("Different blocked populations")
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=DRAWS)
    boots = (weights @ counts.reshape(n, -1)).reshape(DRAWS, len(keys), 3)
    rates = boots * 100.0 / (weights @ size)[:, None, None]
    observed = counts.sum(0) * 100.0 / size.sum()

    def interval(samples):
        return np.percentile(samples, [2.5, 97.5], axis=0).T.round(4).tolist()

    policies = {}
    for i, k in enumerate(keys):
        policies[k] = {
            "all": counts[:, i].sum(0).tolist(),
            "blocked": blocked[:, i].sum(0).tolist(),
            "clear": (counts[:, i] - blocked[:, i]).sum(0).tolist(),
            "ci95_pct": interval(rates[:, i]),
        }
    diffs = {}
    for a, b in comparisons:
        i, j = keys.index(a), keys.index(b)
        diffs[f"{a} minus {b}"] = {
            "delta_pp": (observed[i] - observed[j]).round(4).tolist(),
            "ci95_pp": interval(rates[:, i] - rates[:, j]),
        }
    return {"policies": policies, "paired": diffs}


def verify(data, assets):
    if data["bootstrap"] != {"seed": SEED, "draws": DRAWS, "unit": "scene"} or data[
        "metrics"
    ] != list(METRICS):
        raise ValueError("Changed metric configuration")
    for label, name in ASSETS.items():
        if digest(assets / name) != data["sha256"][label]:
            raise ValueError(f"Weight mismatch {name}")
    for task, n, total, blocked in [("heldout", 45, 1440, 720), ("demo", 38, 280, 70)]:
        rows = data[task]["rooms"]
        if (
            len(rows) != n
            or sum(len(x["blocked"]) for x in rows.values()) != total
            or sum(x["blocked"].count("1") for x in rows.values()) != blocked
        ):
            raise ValueError(f"Incomplete {task}")
        if task == "heldout" and any(x["blocked"] != "0" * 16 + "1" * 16 for x in rows.values()):
            raise ValueError("Unbalanced held-out routes")
        if stats(rows) != data[task]["stats"]:
            raise ValueError(f"Metric mismatch {task}")
    demo = data["demo"]["rooms"]
    train = set(data["train"])
    dev = set(data["dev"])
    if (
        len(train) != 27
        or len(dev) != 10
        or train & dev
        or set(demo) & set(data["heldout"]["rooms"])
        or train | dev != {k for k, r in demo.items() if r["split"] == "train"}
        or sum(len(r["blocked"]) for r in demo.values() if r["split"] == "val") != 8
    ):
        raise ValueError("Room split mismatch")


def build(root, old):
    held, hashes = held_data(root / "escape-test")
    demo = demo_data(root, old, hashes)
    room_info = read(root / "rooms" / "manifest.json")
    dev = {}
    for key in ("bc", "jepa"):
        run = read(root / key / "results.json")
        config = run["config"]
        if (
            hashes[key] != run["sha256"]
            or config["train"]["names"] != room_info["train"]
            or config["dev"]["names"] != room_info["dev"]
            or config["supervised"] != (key == "bc")
        ):
            raise ValueError("Checkpoint split mismatch")
        risk = read(root / f"risk-{key}" / "calibration.json")
        recovery = read(root / f"escape-risk-{key}" / "recovery.json")
        chosen = max(risk["candidates"], key=lambda r: r["score"])
        detour = max((r for r in recovery["choices"] if r["eligible"]), key=lambda r: r["score"])
        if chosen["weight"] != risk["weight"] or detour != recovery["selected"]:
            raise ValueError("Inconsistent development calibration")
        dev[key] = {
            "step": run["selected_step"],
            "seed": config["seed"],
            "risk": risk["weight"],
            "dev_raw": risk["candidates"][0]["rooms"]["all"],
            "dev_risk": chosen["rooms"]["all"],
            "detour": detour["recovery"],
            "random_risk": recovery["choices"][0]["result"]["all"],
            "random_recovery": detour["result"]["all"],
        }
        if key == "jepa":
            dev[key]["probe"] = next(
                r["probe"] for r in run["history"] if r["step"] == run["selected_step"]
            )
    return {
        "metrics": list(METRICS),
        "bootstrap": {"seed": SEED, "draws": DRAWS, "unit": "scene"},
        "sha256": hashes,
        "train": room_info["train"],
        "dev": room_info["dev"],
        "selection": dev,
        "heldout": {"stats": stats(held), "rooms": held},
        "demo": {"stats": stats(demo), "rooms": demo},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/dec20/tof"))
    p.add_argument("--old", type=Path, default=Path("runs/vla/lowlevel"))
    p.add_argument("--assets", type=Path, default=Path("assets/tof"))
    p.add_argument("--output", type=Path, default=Path("reports/tof_transition.json"))
    p.add_argument(
        "--verify", action="store_true", help="Recompute statistics from included episode outcomes"
    )
    args = p.parse_args()
    data = read(args.output) if args.verify else build(args.root, args.old)
    verify(data, args.assets)
    if not args.verify:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(data, indent=1, allow_nan=False) + "\n")
    print("Verified", args.output, digest(args.output))


if __name__ == "__main__":
    main()
