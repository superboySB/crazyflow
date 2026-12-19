"""Compare 500 Hz adaptation under equal training budgets and controlled inference settings."""

import argparse
import json
from pathlib import Path

from scripts.summarize_tof_transition import digest, held_data, read, stats

POLICIES = [
    "guard-fit-bc",
    "guard-fit-jepa",
    "horizon-fit",
    "bypass-fit-bc",
    "bypass-fit",
    "matched-static",
    "matched-bc-slow",
    "matched-fast",
    "matched-fast-static",
]
COMPARISONS = [
    ("bypass-fit", "bypass-fit-bc"),
    ("bypass-fit", "matched-static"),
    ("matched-static", "matched-bc-slow"),
    ("matched-fast-static", "bypass-fit-bc"),
    ("matched-fast", "matched-fast-static"),
    ("bypass-fit", "horizon-fit"),
    ("bypass-fit-bc", "guard-fit-bc"),
    ("matched-static", "guard-fit-jepa"),
    ("guard-fit-jepa", "guard-fit-bc"),
    ("matched-bc-slow", "bypass-fit-bc"),
    ("bypass-fit", "matched-fast"),
    ("matched-fast", "bypass-fit-bc"),
]
SEED = 20271212


def check_pair(jepa, bc):
    x, y = jepa["config"], bc["config"]
    if (
        x["supervised"]
        or not y["supervised"]
        or {k: v for k, v in x.items() if k != "supervised"}
        != {k: v for k, v in y.items() if k != "supervised"}
        or jepa["adaptation"] != bc["adaptation"]
        or jepa["bypass"] != bc["bypass"]
        or "horizon" in bc
        or "horizon" not in jepa
        or list(jepa["settings"][:4]) != list(bc["settings"][:4])
        or list(jepa["settings"][5:]) != list(bc["settings"][5:])
    ):
        raise ValueError("Mismatch in training or detour settings")


def prepare(root):
    import torch

    if (root / "matched.json").exists():
        raise ValueError("Use a new output directory for a new frozen comparison")

    def load(key):
        return torch.load(root / key / "best.pt", map_location="cpu", weights_only=True)

    je = load("bypass-fit")
    bc = load("bypass-fit-bc")
    check_pair(je, bc)
    for key, src, slow, horizon in [
        ("matched-static", je, 0.25, False),
        ("matched-bc-slow", bc, 0.25, False),
        ("matched-fast", je, 0.0, True),
        ("matched-fast-static", je, 0.0, False),
    ]:
        dst = root / key
        dst.mkdir(exist_ok=True)
        model = dict(src)
        model["settings"] = list(src["settings"])
        model["settings"][4] = slow
        if not horizon:
            model.pop("horizon", None)
        torch.save(model, dst / "best.pt")
    hashes = {k: digest(root / k / "best.pt") for k in POLICIES}
    record = {
        "seed": SEED,
        "hashes": hashes,
        "config": je["config"],
        "adaptation": je["adaptation"],
        "initial_steps": [je["step"], bc["step"]],
        "bypass": je["bypass"],
        "horizon": je["horizon"],
    }
    (root / "matched.json").write_text(json.dumps(record, indent=2) + "\n")
    print("Frozen", hashes["bypass-fit-bc"])


def summarize(rows):
    blocked = {k: {name: value[32:] for name, value in scene.items()} for k, scene in rows.items()}
    return {
        "all": stats(rows, POLICIES, COMPARISONS),
        "blocked": stats(blocked, POLICIES, COMPARISONS),
    }


def build(root):
    record = read(root / "matched.json")
    path = root / "matched"
    info = read(path / "summary.json")["manifest"]
    if info["dev"] or info["seed"] != SEED:
        raise ValueError("Expected separate test routes")
    rooms, hashes = held_data(path, POLICIES, 45, 32)
    if hashes != record["hashes"]:
        raise ValueError("Unfrozen controller")
    return {
        "frozen": record,
        "routes": info["routes_sha256"],
        "rooms": rooms,
        "metrics": summarize(rooms),
    }


def verify(data, assets):
    record = data["frozen"]
    rows = data["rooms"]
    train = set(record["config"]["train"]["names"])
    dev = set(record["config"]["dev"]["names"])
    if (
        record["seed"] != SEED
        or len(train) != 27
        or len(dev) != 10
        or len(rows) != 45
        or train & dev
        or set(rows) & (train | dev)
        or set(record["adaptation"]["actual"]["names"]) != train
        or record["config"]["steps"] != 6000
        or record["adaptation"]["steps"] != 2400
        or any(scene["blocked"] != "0" * 32 + "1" * 32 for scene in rows.values())
    ):
        raise ValueError("Invalid experimental split or budget")
    for key, name in [
        ("bypass-fit", "transition-flight-bypass.pt"),
        ("bypass-fit-bc", "supervised-flight-bypass.pt"),
    ]:
        if digest(assets / name) != record["hashes"][key]:
            raise ValueError(f"Asset mismatch {name}")
    if data["metrics"] != summarize(rows):
        raise ValueError("Metric mismatch")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/dec20/tof2"))
    p.add_argument("--assets", type=Path, default=Path("assets/tof"))
    p.add_argument("--output", type=Path, default=Path("reports/tof_matched.json"))
    group = p.add_mutually_exclusive_group()
    group.add_argument("--prepare", action="store_true")
    group.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.prepare:
        prepare(args.root)
        return
    report = read(args.output) if args.verify else build(args.root)
    verify(report, args.assets)
    if not args.verify:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")
    print("Verified", args.output, digest(args.output))


if __name__ == "__main__":
    main()
