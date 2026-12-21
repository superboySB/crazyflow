"""Audit paired flights on the published detour manifest, independently of video selection."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.detour_suite import GROUPS
from scripts.summarize_room import ROOT, check, compare, digest, fingerprint, read

ASSETS = ROOT / "assets"
CASES = ASSETS / "detours/cases.json"
VISIBILITY = ASSETS / "detours/visibility.json"
REPORT = ROOT / "reports/detours.json"
MODELS = {name: cfg[0] for name, cfg in GROUPS.items()}
DIRECT = "-direct"
CODES = {"collision": "C", "max_steps": "T", "model_stop": "F"}


def identities():
    checkpoints = {}
    for group, subdir in MODELS.items():
        for seed in range(3):
            wp = ASSETS / subdir / f"wp-{seed}"
            selection = read(wp / "selected.json")
            sha = digest(wp / "best.pt")
            check(
                sha == selection["sha256"] and selection["seed"] == seed and sha not in checkpoints,
                str(wp),
            )
            checkpoints[sha] = [group, seed, selection["epoch"]]
    return {
        "cases": digest(CASES),
        "checkpoints": checkpoints,
        "tof": digest(ASSETS / "tof/transition-progress-static.pt"),
    }


def decode(row, case, identity):
    b = row["binding"]
    group, seed, epoch = identity["checkpoints"][b["checkpoint_sha256"]]
    check(
        row["cases_sha256"] == identity["cases"]
        and row["scene"] == case["scene"]
        and row["episode"] == case["id"],
        "Wrong manifest",
    )
    check(
        b["seed"] == seed
        and b["epoch"] == epoch
        and b["kind"] == f"wp-net-{seed}"
        and b["ok"]
        and b["upper"] == "metric_" + group.split("-")[1]
        and b["text_split"] == "benchmark"
        and b["text_sha256"] == b["mirror_sha256"]
        and b["tof_sha256"] == identity["tof"]
        and b["controller"] == "transition"
        and b["planner"] == "tof"
        and b["tracker"] == "copy"
        and not b["shuffle"]
        and not b["reactive"]
        and b["carry_waypoint"]
        and b["centered"]
        and b["compass"]
        and b["dual"]
        and b["direct"] == row["policy"].endswith(DIRECT),
        "Wrong policy",
    )
    n = row["steps"]
    stop = row["termination"]
    check(
        row["mode"] == "state_dynamics"
        and n == len(row["commands"]) == len(row["poses"]) - 1
        and 0 <= n <= 100
        and (stop != "max_steps" or n == 100),
        "Invalid flight length",
    )
    start = row["poses"][0]
    xyz = case["start_xyz"]
    check(np.allclose(start[:2], [xyz[0], -xyz[2]], rtol=0, atol=1e-5), "Wrong start")
    pairing = fingerprint([row["scene"], row["episode"], row["instruction"], row["seed"], start])
    stats = row["detour"]
    code = CODES[stop]
    if b["direct"]:
        check(stats["guard_steps"] == 0, "Bypass used the guard")
        group += DIRECT
    if row["metrics"]["success"]:
        check(stop == "model_stop", "Success without STOP")
        code = "S"
    values = [
        code,
        round(row["metrics"]["spl"], 7),
        round(stats["chord_blocked_m"], 5),
        round(stats["deviation_m"], 5),
    ]
    return (group, seed), pairing, values


def collect(folders, cases, identity):
    index = {c["id"]: i for i, c in enumerate(cases)}
    text = set()
    pairs = {}
    runs = {m + s: [None] * (len(cases) * 3) for m in MODELS for s in ("", DIRECT)}
    for folder in folders:
        files = sorted(folder.glob("*__*.json"))
        check(files, f"No flights under {folder}")
        for file in files:
            row = read(file)
            i = index[row["episode"]]
            (name, seed), pairing, v = decode(row, cases[i], identity)
            text.add(row["binding"]["text_sha256"])
            check(
                pairs.setdefault(i, pairing) == pairing,
                "Different instructions, simulation seeds or starts",
            )
            check(runs[name][3 * i + seed] is None, "Repeated case, seed or policy")
            runs[name][3 * i + seed] = v
    check(
        len(text) == 1 and all(None not in run for run in runs.values()),
        "Incomplete or mixed evaluation",
    )
    return {
        "assets": identity,
        "text_sha256": text.pop(),
        "starts": [pairs[i] for i in range(len(cases))],
        "runs": runs,
    }


def score(runs, cases, mask):
    keep = np.repeat(mask, 3)
    rooms = np.repeat([c["scene"] for c in cases], 3)[keep]
    names = np.unique(rooms)
    design = (names[:, None] == rooms).astype(float)
    n = len(names)
    weights = np.random.default_rng(231).multinomial(n, np.ones(n) / n, 10000).astype(float)
    outcome = {}
    totals = {}
    for name, run in runs.items():
        codes = np.array([v[0] for v in run])
        values = np.array([v[1:] for v in run], dtype=float)
        check(
            values.shape == (len(keep), 3)
            and set(codes) <= set("SFCT")
            and np.isfinite(values).all()
            and (values >= 0).all()
            and (values[:, 0] <= 1).all()
            and (values[codes != "S", 0] == 0).all(),
            "Invalid outcomes",
        )
        c = outcome[name] = codes[keep]
        totals[name] = {
            "success": int(sum(c == "S")),
            "collision": int(sum(c == "C")),
            "timeout": int(sum(c == "T")),
            "wrong_stop": int(sum(c == "F")),
            "spl": round(float(values[keep, 0].mean()), 5),
        }
    comparisons = {}
    for m in MODELS:
        totals[m]["success_vs_collision"] = int(
            sum((outcome[m] == "S") & (outcome[m + DIRECT] == "C"))
        )
    for a, b in [
        ("short-jepa", "short-bc"),
        ("full-jepa", "full-bc"),
        ("short-jepa", "full-jepa"),
        ("short-jepa", "short-jepa-direct"),
    ]:
        comparisons[a + " vs " + b] = compare(outcome[a] == "S", outcome[b] == "S", design, weights)
    return {
        "rooms": n,
        "cases": int(sum(mask)),
        "flights_per_row": len(rooms),
        "totals": totals,
        "paired": comparisons,
    }


def verify_clips(report, cases):
    playlist = read(ASSETS / "detours/playlist.json")
    check(len({c["id"] for c in playlist}) == len(playlist) == 5, "Expected five distinct demos")
    visible = {c["id"] for c in read(VISIBILITY) if c["visible"]}
    check(all(c["id"] in visible for c in playlist), "Ambiguous first view")
    for item in playlist:
        i = next(i for i, c in enumerate(cases) if c["id"] == item["id"])
        for suffix in ("", DIRECT):
            p = REPORT.parent / "detours" / (item["id"] + "__" + item["policy"] + suffix + ".json")
            r = read(p)
            (group, seed), pairing, v = decode(r, cases[i], report["assets"])
            check(
                group == "short-jepa" + suffix
                and seed == 0
                and report["starts"][i] == pairing
                and report["runs"][group][3 * i] == v
                and report["text_sha256"] == r["binding"]["text_sha256"],
                "Mismatched clip",
            )
            check(v[0] == "C" if suffix else v[0] == "S" and min(v[2:]) >= 0.35, "No paired detour")


def summarize(report, cases):
    check(
        len(cases) == 71
        and len({c["id"] for c in cases}) == len(cases)
        and len(report["starts"]) == len(set(report["starts"])) == len(cases)
        and set(report["runs"]) == {m + s for m in MODELS for s in ("", DIRECT)},
        "Incomplete suite",
    )
    result = {"all": score(report["runs"], cases, [True] * len(cases))}
    visible = read(VISIBILITY)
    check(
        [r["id"] for r in visible] == [c["id"] for c in cases]
        and all(type(r["visible"]) is bool for r in visible),
        "Unmatched visibility labels",
    )
    result["visible"] = score(report["runs"], cases, [r["visible"] for r in visible])
    result["visibility_sha256"] = digest(VISIBILITY)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify", nargs="?", const=REPORT, type=Path)
    mode.add_argument("--flights", nargs="+", type=Path)
    p.add_argument("--output", type=Path, default=Path("/nav/runs/detours/summary.json"))
    a = p.parse_args()
    cases = read(CASES)
    identity = identities()
    if a.verify:
        report = read(a.verify)
        check(report["assets"] == identity, "Changed cases or checkpoints")
        check(summarize(report, cases) == report["statistics"], "Statistics mismatch")
        if a.verify.resolve() == REPORT.resolve():
            verify_clips(report, cases)
    else:
        report = collect(a.flights, cases, identity)
        report["statistics"] = summarize(report, cases)
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n")
    print(json.dumps(report["statistics"], indent=2))


if __name__ == "__main__":
    main()
