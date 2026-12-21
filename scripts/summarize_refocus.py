"""Compare complete three-seed policies against published guarded flights."""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from scripts.summarize_detours import CASES, VISIBILITY
from scripts.summarize_room import ROOT, check, compare, digest, fingerprint, read
from scripts.summarize_short import RESTORED_EVAL_SHA

REPORT = ROOT / "reports/refocus.json"
SEEDS = (0, 1, 2)
BASE = ("short-jepa", "short-bc")
PROTOCOL = {
    "mode": "dynamics",
    "max_steps": 100,
    "stop_threshold": 0.5,
    "stop_confirmations": 2,
    "geometry": "clearance",
    "braking_band": True,
}


def reference(standard):
    """Preserve the original task order, trajectory seeds, and exact reset poses."""
    if standard:
        pairing = read(ROOT / "reports/room.json")["pairing"]
        base = read(ROOT / "reports/short.json")["runs"]
        tasks = [tuple(t) for t in pairing["tasks"]]
        starts = pairing["starts"]
        check(len(tasks) == 157 and len(set(tasks)) == 157, "Missing benchmark tasks")
        runs = {}
        for name, method in zip(BASE, ("band", "band-bc"), strict=True):
            r = base[method]
            check(
                r["starts"] == starts and r["tasks"] == fingerprint(tasks),
                "Original benchmark pairing changed",
            )
            runs[name] = {"outcomes": r["outcomes"], "spl": r["spl"]}
        return {"tasks": tasks, "cases": "benchmark", "starts": starts, "runs": runs}

    baseline = read(ROOT / "reports/detours.json")
    cases = read(CASES)
    visibility = read(VISIBILITY)
    tasks = [(c["scene"], c["id"]) for c in cases]
    check(
        len(tasks) == len(set(tasks)) == 71
        and digest(CASES) == baseline["assets"]["cases"]
        and digest(VISIBILITY) == baseline["statistics"]["visibility_sha256"]
        and [v["id"] for v in visibility] == [t[1] for t in tasks],
        "Detour reference changed",
    )
    runs = {
        name: {
            "outcomes": "".join(r[0] for r in baseline["runs"][name]),
            "spl": [r[1] for r in baseline["runs"][name]],
        }
        for name in BASE
    }
    return {
        "tasks": tasks,
        "cases": digest(CASES),
        "starts": fingerprint([s for s in baseline["starts"] for _ in SEEDS]),
        "visible": [v["visible"] for v in visibility],
        "runs": runs,
    }


def model(policy, b, tof, text):
    check(
        re.fullmatch(r"[A-Za-z0-9-]+[012]", policy),
        f"Expected policy prefix and seed 0, 1 or 2: {policy}",
    )
    prefix, seed = policy[:-1], int(policy[-1])
    check(
        prefix not in BASE
        and b["seed"] == seed
        and b["kind"] == f"wp-net-{seed}"
        and b["ok"]
        and b["tracker"] == "copy"
        and not b["direct"]
        and not b["shuffle"]
        and not b["reactive"]
        and b["carry_waypoint"]
        and b["compass"]
        and b["centered"]
        and b["dual"]
        and b["controller"] == "transition"
        and b["planner"] == "tof"
        and b["tof_sha256"] == tof
        and b["text_split"] == "benchmark"
        and b["text_sha256"] == b["mirror_sha256"] == text,
        f"Unmatched controller, text, or training seed for {policy}",
    )
    return (
        prefix,
        seed,
        {k: b[k] for k in ("seed", "upper", "epoch", "checkpoint_sha256")}
        | {"fusion": b.get("fusion", "legacy")},
    )


def record(r, standard):
    n = r["steps"]
    ok = r["metrics"]["success"]
    stop = r["termination"]
    probs = r["stop_probabilities"]
    check(
        r["mode"] == "state_dynamics"
        and 0 <= n <= 100
        and len(r["poses"]) == n + 1
        and len(r["commands"]) == n
        and stop in ("model_stop", "collision", "max_steps")
        and (not ok or stop == "model_stop")
        and (stop != "max_steps" or n == 100)
        and len(probs) == n + int(stop == "model_stop")
        and all(0 <= p <= 1 for p in probs)
        and [i for i in range(1, len(probs)) if min(probs[i - 1 : i + 1]) >= 0.5]
        == ([n] if stop == "model_stop" else []),
        f"Invalid flight or STOP sequence in {r['episode']}",
    )
    start = [r["instruction"], r["poses"][0], r["seed"]]
    start = (
        start + [r["floor_y_m"]]
        if standard
        else [r["scene"], r["episode"], r["instruction"], r["seed"], r["poses"][0]]
    )
    code = "S" if ok else {"collision": "C", "max_steps": "T", "model_stop": "F"}[stop]
    return fingerprint(start), code, r["metrics"]["spl"]


def collect(folders, reference, metadata):
    standard = reference["cases"] == "benchmark"
    tasks = reference["tasks"]
    index = {key: i for i, key in enumerate(tasks)}
    models = {}
    rows = {}
    for path in folders:
        files = sorted(path.glob("*__*.json"))
        check(files, f"No flight records in {path}")
        configs = {}
        for cfg in path.glob("config-*.json"):
            config = read(cfg)
            check(
                all(config.get(k) == v for k, v in PROTOCOL.items())
                and config["cases"] == reference["cases"],
                f"Wrong protocol in {cfg}",
            )
            for label, binding in config["policies"].items():
                check(
                    configs.setdefault(label, binding) == binding,
                    f"Policy changed between shards in {path}",
                )
        seen = set()
        for file in files:
            r = read(file)
            label = r["policy"]
            seen.add(label)
            b = r["binding"]
            scene, episode = r["scene"], r["episode"]
            stem = f"{scene}-{episode}" if standard else episode
            check(
                (scene, episode) in index
                and r["cases_sha256"] == reference["cases"]
                and file.name == f"{stem}__{label}.json"
                and (not configs or configs.get(label) == b),
                f"Unmatched task or binding in {file}",
            )
            text = metadata.setdefault("text_sha256", b["text_sha256"])
            name, seed, info = model(label, b, metadata["tof_sha256"], text)
            key = (name, seed)
            check(models.setdefault(key, info) == info, f"Inconsistent model for {label}")
            pos = index[(scene, episode)] * 3 + seed
            ordered = rows.setdefault(name, [None] * (len(tasks) * 3))
            check(ordered[pos] is None, f"Duplicate flight {file.name}")
            ordered[pos] = record(r, standard)
        check(
            not configs or seen == set(configs),
            f"Missing declared policies in {path}: {sorted(set(configs) - seen)}",
        )

    runs = {}
    for name, ordered in sorted(rows.items()):
        missing = [f"{tasks[k // 3]} seed {k % 3}" for k, r in enumerate(ordered) if r is None]
        check(not missing, f"Incomplete {name}: {len(missing)} missing, first {missing[:3]}")
        starts = fingerprint([r[0] for r in ordered])
        reference.setdefault("starts", starts)
        check(
            starts == reference["starts"],
            f"Changed task seeds, instructions or initial poses in {name}",
        )
        spec = [models[name, s] for s in SEEDS]
        check(
            metadata["models"].setdefault(name, spec) == spec,
            f"Different weights or fusion across suites for {name}",
        )
        runs[name] = {
            "starts": starts,
            "outcomes": "".join(r[1] for r in ordered),
            "spl": [r[2] for r in ordered],
        }
    return {"reference_sha256": fingerprint(reference), "runs": runs}


def read_pilot(folders):
    ref = reference(False)
    starts = read(ROOT / "reports/detours.json")["starts"]
    sha = digest(ROOT / "assets/short/jepa/wp-0/best.pt")
    tof = digest(ROOT / "assets/tof/transition-progress-static.pt")
    text = read(ROOT / "reports/detours.json")["text_sha256"]
    data = {}
    for folder in folders:
        for path in sorted(folder.glob("*__*.json")):
            r = read(path)
            name, seed, info = model(r["policy"], r["binding"], tof, text)
            check(
                seed == 0
                and info["fusion"] == name
                and info["checkpoint_sha256"] == sha
                and r["cases_sha256"] == ref["cases"],
                f"Wrong pilot binding {path}",
            )
            index = ref["tasks"].index((r["scene"], r["episode"]))
            pos, result, spl = record(r, False)
            rows = data.setdefault(name, {})
            check(
                pos == starts[index] and index not in rows,
                f"Wrong or duplicate pilot flight {path}",
            )
            rows[index] = (result, spl)
    return {
        name: {
            "outcomes": "".join(rows[i][0] for i in range(len(starts))),
            "spl": [rows[i][1] for i in range(len(starts))],
        }
        for name, rows in sorted(data.items())
    }


def pilot_results(data):
    from scale_nav.refocus import RULES

    ref = reference(False)
    mask = np.asarray(ref["visible"], dtype=bool)
    check(set(data) == set(RULES) - {"legacy"}, "Missing pilot settings")
    result = {}
    for name, r in data.items():
        codes = np.array(list(r["outcomes"]))
        spl = np.asarray(r["spl"])
        check(
            codes.shape == mask.shape == spl.shape
            and set(codes) <= set("SFCT")
            and np.all((spl >= 0) & (spl <= 1))
            and np.all(spl[codes != "S"] == 0),
            "Invalid pilot",
        )
        result[name] = {
            "success": int(sum(codes == "S")),
            "visible": int(sum(codes[mask] == "S")),
            "timeout": int(sum(codes == "T")),
            "collision": int(sum(codes == "C")),
            "spl": round(float(spl.mean()), 6),
        }
    return result


def score(runs, tasks, mask, extra=()):
    keep = np.repeat(mask, 3)
    rooms = np.repeat([t[0] for t in tasks], 3)[keep]
    names = np.unique(rooms)
    n = len(names)
    design = (names[:, None] == rooms).astype(float)
    weights = np.random.default_rng(231).multinomial(n, np.ones(n) / n, 10000).astype(float)
    totals = {}
    success = {}
    for name, r in runs.items():
        codes = np.array(list(r["outcomes"]))
        spl = np.array(r["spl"], float)
        check(
            codes.shape == spl.shape == keep.shape
            and set(codes) <= set("SFCT")
            and np.all((spl >= 0) & (spl <= 1))
            and np.all(spl[codes != "S"] == 0),
            f"Invalid outcomes for {name}",
        )
        code = codes[keep]
        hit = success[name] = code == "S"
        totals[name] = {
            "success": int(hit.sum()),
            "sr": round(float(hit.mean()), 6),
            "success_by_seed": hit.reshape(-1, 3).sum(0).tolist(),
            "collision": int(sum(code == "C")),
            "timeout": int(sum(code == "T")),
            "wrong_stop": int(sum(code == "F")),
            "spl": round(float(spl[keep].mean()), 6),
        }
    pairs = []
    if set(BASE) <= set(runs):
        pairs += [(key, "short-jepa") for key in runs if key not in BASE]
        pairs += [("short-jepa", "short-bc")]
    if "oldj" in runs and "gsj" in runs:
        pairs.append(("gsj", "oldj"))
    if "oldb" in runs and "gsb" in runs:
        pairs.append(("gsb", "oldb"))
    pairs += [(key, key[:-1] + "b") for key in runs if key.endswith("j") and key[:-1] + "b" in runs]
    pairs.extend((a, b) for a, b in extra if a in runs and b in runs)
    paired = {f"{a} vs {b}": compare(success[a], success[b], design, weights) for a, b in pairs}
    return {
        "rooms": n,
        "cases": int(sum(mask)),
        "flights_per_row": len(rooms),
        "totals": totals,
        "paired": paired,
    }


RESAMPLED = ROOT / "assets/detours/resampled.json"


def challenge():
    previous = read(CASES)
    current = read(RESAMPLED)
    tasks = [(r["scene"], r["id"]) for r in current]
    check(len(tasks) == len(set(tasks)) and len(tasks) > 0, "Duplicate or empty resampling")
    for r in current:
        start = np.asarray(r["start_xyz"])[[0, 2]]
        g = r["geometry"]
        check(
            g["blocked_m"] >= 0.55
            and g["shortest_m"] <= 4.95
            and all(
                np.linalg.norm(start - np.asarray(z["start_xyz"])[[0, 2]]) >= 0.5
                for z in previous
                if r["scene"] == z["scene"]
            ),
            f"Unexpected resampled start {r['id']}",
        )
    path = RESAMPLED.with_name("resampled_visibility.json")
    labels = read(path)
    check(
        [r["id"] for r in current] == [z["id"] for z in labels]
        and all(isinstance(z["visible"], bool) and z["note"].strip() for z in labels),
        "Invalid visibility review",
    )
    return {
        "tasks": tasks,
        "cases": digest(RESAMPLED),
        "runs": {},
        "visibility_sha256": digest(path),
        "visible": [z["visible"] for z in labels],
    }


def published(report):
    """Tie all released rows to a training run and the appropriate inference rule."""
    expected = {}
    trained = read(ROOT / "reports/consistent.json")["runs"]
    offset = read(ROOT / "reports/offset.json")["training"]

    def add(prefix, group, method, rules):
        hashes = []
        for i in SEEDS:
            if group in ("consistent", "short") and method in ("jepa", "bc"):
                folder = ROOT / "assets" / group / method / f"wp-{i}"
                meta = read(folder / "selected.json")
                check(
                    meta["seed"] == i and meta["sha256"] == digest(folder / "best.pt"),
                    f"Invalid deployed checkpoint {folder}",
                )
            if group == "consistent":
                pick = trained[method][i]
                if method in ("jepa", "bc"):
                    check(
                        meta["sha256"] == pick["export"]
                        and meta["training_sha256"] == pick["trained"],
                        "Wrong training run",
                    )
                hashes.append((pick["epoch"], pick["export"]))
            else:
                if group == "offset":
                    meta = offset[method][i]["export"]
                hashes.append((meta["epoch"], meta["sha256"]))
        for label, rule in rules.items():
            name = label + prefix
            expected[name] = [
                {
                    "seed": i,
                    "upper": "metric_bc" if prefix == "b" else "metric_jepa",
                    "epoch": epoch,
                    "checkpoint_sha256": sha,
                    "fusion": rule,
                }
                for i, (epoch, sha) in enumerate(hashes)
            ]

    for suffix, method in (("j", "jepa"), ("b", "bc")):
        add(
            suffix, "short", method, {"sr": "reach", "sm": "median", "ss": "slide", "old": "legacy"}
        )
        add(
            suffix,
            "consistent",
            method,
            dict(
                gd="bearing",
                gu="bearingfree",
                g="legacy",
                gr="reach",
                ge="event",
                gf="refresh",
                gs="slide",
                gl="release",
                gh="handoff",
                **({"gx": "slideonly"} if suffix == "j" else {}),
            ),
        )
        add(suffix, "offset", method, {"o": "legacy", "or": "reach", "os": "slide"})
        add(suffix, "offset", "far" if suffix == "j" else "far-bc", {"fs": "slide"})
    for tag, method in (("ba", "base"), ("cx", "geometry"), ("tr", "rollout")):
        add("j", "consistent", method, {tag: "slide"})
    details = read(ROOT / "reports/refocus_pairs.json")
    check(
        details["cases_sha256"] == digest(CASES)
        and details["visibility_sha256"] == digest(VISIBILITY)
        and details["tof_sha256"] == report["tof_sha256"]
        and details["text_sha256"] == report["text_sha256"],
        "Unmatched localization data",
    )
    for tag, spec in details["methods"].items():
        rows = expected["oldj" if tag == "short-jepa" else tag]
        check(
            [m["checkpoint_sha256"] for m in rows] == spec["checkpoints"]
            and spec["fusion"] == rows[0]["fusion"]
            and spec["upper"] == rows[0]["upper"],
            f"Unmatched localization model {tag}",
        )
    for panel in ("all", "visible"):
        totals = report["statistics"][panel]["totals"]
        for label, data in details[panel].items():
            left, right = label.split(" vs ")
            check(
                data["success"]["a"] == totals[left]["success"]
                and data["success"]["b"] == totals[right]["success"]
                and data["flights"] == report["statistics"][panel]["flights_per_row"]
                and data["at_exit"]["flights"] <= data["crossed"]["both"]
                and data["one_second"]["flights"] <= data["at_exit"]["flights"],
                f"Unmatched paired outcomes {panel} {label}",
            )
    check("pilot" in report, "Missing pilot outcomes")
    check(report["models"] == expected, "Published training, weights or fusion changed")
    groups = {
        "detours": set(expected) - {"oldj", "oldb"},
        "standard": {"gsj", "gsb", "smj", "smb", "guj", "gub"},
        "resampled": {"gsj", "gsb", "oldj", "oldb", "guj", "gub"},
    }
    check(
        {k: set(v["runs"]) for k, v in report["panels"].items()} == groups,
        "Missing published comparisons",
    )


def validate(report):
    check(
        report["tof_sha256"] == digest(ROOT / "assets/tof/transition-progress-static.pt"),
        "Changed ToF",
    )
    text = read(ROOT / "reports/detours.json")["text_sha256"]
    check(report["text_sha256"] in (text, RESTORED_EVAL_SHA), "Unknown text cache")
    panels = report["panels"]
    check(panels and set(panels) <= {"detours", "standard", "resampled"}, "No known panel")
    models = report["models"]
    check(set(models) == {k for p in panels.values() for k in p["runs"]}, "Unmatched weights")
    for name, spec in models.items():
        check(
            name not in BASE
            and [m["seed"] for m in spec] == list(SEEDS)
            and len({m["upper"] for m in spec}) == len({m["fusion"] for m in spec}) == 1
            and len({m["checkpoint_sha256"] for m in spec}) == 3
            and all(
                re.fullmatch("[0-9a-f]{64}", m["checkpoint_sha256"])
                and m["epoch"] >= 1
                and m["upper"] in ("metric_jepa", "metric_bc")
                and m["fusion"]
                for m in spec
            ),
            f"Inconsistent seeds, weights or settings for {name}",
        )
        if name.endswith("j") and name[:-1] + "b" in models:
            bc = models[name[:-1] + "b"][0]
            check(
                spec[0]["upper"] == "metric_jepa"
                and bc["upper"] == "metric_bc"
                and spec[0]["fusion"] == bc["fusion"],
                f"Unmatched BC pair for {name}",
            )
    extra = report.get("extra_pairs", [])
    for a, b in extra:
        check(
            a != b
            and any(
                {a, b} <= set(p["runs"]) | (set() if k == "resampled" else set(BASE))
                for k, p in panels.items()
            ),
            f"No joint evaluation for {a} vs {b}",
        )
    result = {}
    for name, panel in panels.items():
        if name == "resampled":
            ref = challenge()
            ref["starts"] = next(iter(panel["runs"].values()))["starts"]
        else:
            ref = reference(name == "standard")
        check(
            panel["reference_sha256"] == fingerprint(ref)
            and panel["runs"]
            and all(v["starts"] == ref["starts"] for v in panel["runs"].values()),
            "Changed reference or starts",
        )
        runs = ref["runs"] | panel["runs"]
        tasks = ref["tasks"]
        result["all" if name == "detours" else name] = score(
            runs, tasks, [True] * len(tasks), extra
        )
        if any(ref.get("visible", ())):
            key = "visible" if name == "detours" else "resampled_visible"
            result[key] = score(runs, tasks, ref["visible"], extra)
    if "pilot" in report:
        result["pilot"] = pilot_results(report["pilot"])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--flights", nargs="+", type=Path)
    p.add_argument("--replay", type=Path, help="Compare all saved suites from a refocus_suite root")
    p.add_argument("--standard-flights", nargs="+", type=Path)
    p.add_argument("--resampled-flights", nargs="+", type=Path)
    p.add_argument("--pilot", nargs="+", type=Path)
    p.add_argument(
        "--pair",
        action="append",
        nargs=2,
        default=[],
        metavar=("A", "B"),
        help="Extra A minus B comparison in each common panel. Repeat to add more.",
    )
    p.add_argument("--output", type=Path, default=Path("/nav/runs/refocus/summary.json"))
    p.add_argument("--verify", nargs="?", const=REPORT, type=Path)
    a = p.parse_args()
    if a.replay:
        if a.verify or a.flights or a.standard_flights or a.resampled_flights or a.pilot:
            p.error("--replay takes a single parent folder")

        def directories(name):
            return sorted({file.parent for file in (a.replay / name).glob("*/*__*.json")})

        a.flights = directories("detours")
        a.standard_flights = directories("standard")
        a.resampled_flights = directories("resampled")
        a.pilot = directories("pilot")
    if a.verify:
        if a.flights or a.standard_flights or a.resampled_flights or a.pilot or a.pair:
            p.error("--verify cannot be combined with new flights or pairs")
        report = read(a.verify)
        if a.verify.resolve() == REPORT.resolve():
            published(report)
        check(validate(report) == report["statistics"], "Statistics mismatch")
    else:
        if not (a.flights or a.standard_flights or a.resampled_flights):
            p.error("Supply at least one flight directory")
        report = {
            "extra_pairs": a.pair,
            "models": {},
            "panels": {},
            "tof_sha256": digest(ROOT / "assets/tof/transition-progress-static.pt"),
        }
        for name, folders in (("detours", a.flights), ("standard", a.standard_flights)):
            if folders:
                report["panels"][name] = collect(folders, reference(name == "standard"), report)
        if a.resampled_flights:
            report["panels"]["resampled"] = collect(a.resampled_flights, challenge(), report)
        if a.pilot:
            report["pilot"] = read_pilot(a.pilot)
        report["statistics"] = validate(report)
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n")
    print(json.dumps(report["statistics"], indent=2))


if __name__ == "__main__":
    main()
