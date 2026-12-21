"""Audit trajectories and summarize paired comparisons with a room cluster bootstrap."""

import hashlib
import json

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
