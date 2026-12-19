"""Freeze matched ToF controllers on development flights and audit fresh test routes."""

import argparse
import json
from pathlib import Path

from scripts.summarize_tof_transition import digest, held_data, lines, read, stats

POLICIES = [
    "escape-bc",
    "escape-jepa",
    "guard-bc",
    "guard-jepa",
    "guard-margin-bc",
    "guard-margin-jepa",
    "guard-fit-bc",
    "guard-fit-jepa",
    "horizon-base-static",
    "horizon-base",
    "horizon-margin-static",
    "horizon-margin",
    "horizon-fit-static",
    "horizon-fit",
]
JEPA = [k for k in POLICIES if "jepa" in k or k.startswith("horizon")]
SUPERVISED = [k for k in POLICIES if k.endswith("bc")]
ASSETS = {"jepa": "transition-guard.pt", "bc": "supervised-guard.pt"}
DETOURS = [("bypass-" + k, "horizon-" + k) for k in ("base", "margin", "fit")] + [
    ("bypass-bc", "guard-margin-bc")
]
BYPASS = [name for pair in DETOURS for name in pair]
BYPASS_PAIRS = DETOURS + [
    ("bypass-margin", "bypass-bc"),
    ("bypass-base", "bypass-bc"),
    ("bypass-fit", "bypass-bc"),
]
BYPASS_ASSETS = {
    "bypass-margin": "transition-bypass.pt",
    "bypass-bc": "supervised-bypass.pt",
    "bypass-base": "transition-progress-bypass.pt",
    "bypass-fit": "transition-flight-bypass.pt",
}
DEVELOPMENT = (10, 96, 20340226)
HELDOUT = (45, 32, 20270301)


def table(root, development):
    size, count, seed = DEVELOPMENT if development else HELDOUT
    manifest = read(root / "summary.json")["manifest"]
    if manifest["dev"] != development or manifest["seed"] != seed:
        raise ValueError("Unexpected evaluation split or route seed")
    rows, hashes = held_data(root, POLICIES, size, count)
    return {"rows": rows, "hashes": hashes, "routes": manifest["routes_sha256"]}


def choose(dev):
    def score(key):
        outcomes = "".join(x[key] for x in dev["rows"].values())
        return (outcomes.count("R") - 0.6 * outcomes.count("C")) / len(outcomes)

    return {"jepa": max(JEPA, key=score), "bc": max(SUPERVISED, key=score)}


def freeze(root):
    dev = table(root / "selection", True)
    selection = choose(dev)
    print("frozen", selection)
    return {"development": dev, "selection": selection}


def progress(dev):
    # Secondary analysis, reported separately from the originally frozen criterion.
    return max(JEPA, key=lambda k: sum(row[k].count("R") for row in dev["rows"].values()))


def comparisons(selected):
    jepa, bc = selected["jepa"], selected["bc"]
    pairs = [(jepa, "escape-jepa"), (bc, "escape-bc"), (jepa, bc)]
    for model in ("base", "margin", "fit"):
        key = f"horizon-{model}"
        pairs.append((key, key + "-static"))
        prefix = "guard" if model == "base" else "guard-" + model
        pairs.append((prefix + "-jepa", prefix + "-bc"))
        pairs.append((key, prefix + "-bc"))
        pairs.append((key, "escape-jepa"))
        pairs.append((key, bc))
    return list(dict.fromkeys(pairs))


DEMO = ["escape-bc", "escape-jepa", "bc", "jepa", "progress"]
DEMO_DELTAS = [
    ("bc", "escape-bc"),
    ("jepa", "escape-jepa"),
    ("jepa", "bc"),
    ("progress", "escape-jepa"),
    ("progress", "bc"),
]


def demo(root, old, frozen):
    from scripts.check_tof_foundation import paired, summarize

    rows = {}
    controls = None
    for policy in DEMO:
        path = (
            old / (policy + "-eval") if policy.startswith("escape") else root / ("demo-" + policy)
        )
        data = lines(path / "transition.jsonl")
        info = read(path / "transition.json")
        key = (
            progress(frozen["development"])
            if policy == "progress"
            else frozen["selection"].get(policy, policy)
        )
        if (
            len(data) != 280
            or len({r["episode"] for r in data}) != 280
            or info["checkpoint_sha256"] != frozen["development"]["hashes"][key]
            or info["groups"] != summarize(data)
            or info["dynamics"] != "crazyflow_cf21b_500"
            or info["max_commands"] != 100
            or info["endpoint_radius_m"] != 0.75
        ):
            raise ValueError("Unexpected serial flight data")
        if controls is None:
            controls = data
        paired(controls, data)
        for r in data:
            row = rows.setdefault(r["scene"], dict.fromkeys(DEMO + ["blocked"], ""))
            if policy == DEMO[0]:
                row["blocked"] += str(int(r["line_blocked"]))
            row[policy] += {"reached": "R", "collision": "C", "stalled": "T", "timeout": "T"}[
                r["termination"]
            ]
    return {"rows": rows, "stats": stats(rows, DEMO, DEMO_DELTAS)}


def bypass(root, development=True):
    path = root / ("bypass-audit" if development else "bypass-secondary")
    seed, n, count = (20370601, 10, 64) if development else (20271004, 45, 16)
    manifest = read(path / "summary.json")["manifest"]
    if manifest["dev"] != development or manifest["seed"] != seed:
        raise ValueError("Wrong short-detour sample")
    rows, hashes = held_data(path, BYPASS, n, count)
    settings = {}
    for name, _ in DETOURS:
        run = read(root / name / "bypass.json")
        trials = run["verification"]
        limit = trials[0]["rates"][1] + 0.015
        best = max((r for r in trials if r["rates"][1] <= limit), key=lambda r: r["score"])
        if best != run["selected"]:
            raise ValueError("Unexpected bypass setting")
        settings[name] = best["settings"]
    return {
        "settings": settings,
        "hashes": hashes,
        "routes": manifest["routes_sha256"],
        "rows": rows,
        "stats": stats(rows, BYPASS, BYPASS_PAIRS),
    }


def verify(report, assets):
    dev = report["development"]
    test = report["heldout"]
    keys = report["selection"]
    if keys != choose(dev) or dev["hashes"] != test["hashes"]:
        raise ValueError("Checkpoint selection or hash mismatch")
    if set(dev["rows"]) & set(test["rows"]) or dev["routes"] == test["routes"]:
        raise ValueError("Overlapping rooms or routes")
    for split, meta in ((dev, DEVELOPMENT), (test, HELDOUT)):
        n, count, _ = meta
        if len(split["rows"]) != n or any(
            r["blocked"] != "0" * count + "1" * count for r in split["rows"].values()
        ):
            raise ValueError("Incorrect number of scenes or routes")
        if split["stats"] != stats(split["rows"], POLICIES, comparisons(keys)):
            raise ValueError("Invalid report metrics")
    experiment = report["bypass"]
    if (
        set(experiment["rows"]) != set(dev["rows"])
        or any(r["blocked"] != "0" * 64 + "1" * 64 for r in experiment["rows"].values())
        or any(experiment["hashes"][k] != dev["hashes"][k] for _, k in DETOURS)
        or experiment["stats"] != stats(experiment["rows"], BYPASS, BYPASS_PAIRS)
    ):
        raise ValueError("Invalid short-detour diagnostic")
    second = report["secondary"]
    if (
        set(second["rows"]) != set(test["rows"])
        or second["hashes"] != experiment["hashes"]
        or second["settings"] != experiment["settings"]
        or second["routes"] == test["routes"]
        or any(r["blocked"] != "0" * 16 + "1" * 16 for r in second["rows"].values())
        or second["stats"] != stats(second["rows"], BYPASS, BYPASS_PAIRS)
    ):
        raise ValueError("Invalid secondary room assessment")
    for key, path in BYPASS_ASSETS.items():
        if digest(assets / path) != experiment["hashes"][key]:
            raise ValueError(f"Mismatch in detour asset {path}")
    check = report["demo"]
    rows = check["rows"]
    if (
        len(rows) != 38
        or set(rows) & set(test["rows"])
        or not set(dev["rows"]).issubset(rows)
        or sum(len(r["blocked"]) for r in rows.values()) != 280
        or sum(r["blocked"].count("1") for r in rows.values()) != 70
        or stats(rows, DEMO, DEMO_DELTAS) != check["stats"]
    ):
        raise ValueError("Invalid demonstration report")
    if (
        report["progress"] != progress(dev)
        or digest(assets / "transition-progress.pt") != dev["hashes"][report["progress"]]
    ):
        raise ValueError("Mismatch in the secondary arrival-only analysis")
    for kind, path in ASSETS.items():
        if digest(assets / path) != dev["hashes"][keys[kind]]:
            raise ValueError(f"Incorrect deployment asset {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/dec20/tof2"))
    p.add_argument("--old", type=Path, default=Path("runs/dec20/tof"))
    p.add_argument("--assets", type=Path, default=Path("assets/tof"))
    p.add_argument("--output", type=Path, default=Path("reports/tof_guard.json"))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = p.parse_args()
    selection = args.root / "freeze.json"
    if args.freeze:
        frozen = freeze(args.root)
        if selection.exists() and frozen != read(selection):
            raise ValueError("Frozen development record has changed")
        selection.write_text(json.dumps(frozen, indent=1) + "\n")
        return
    if args.verify:
        report = read(args.output)
    else:
        report = read(selection)
        if report != freeze(args.root):
            raise ValueError("Results changed after freezing")
        report["heldout"] = table(args.root / "heldout", False)
        report["progress"] = progress(report["development"])
        report["demo"] = demo(args.root, args.old, report)
        report["bypass"] = bypass(args.root)
        report["secondary"] = bypass(args.root, False)
        for task in ("development", "heldout"):
            report[task]["stats"] = stats(
                report[task]["rows"], POLICIES, comparisons(report["selection"])
            )
    verify(report, args.assets)
    if not args.verify:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")
    print("Verified", args.output, digest(args.output))


if __name__ == "__main__":
    main()
