"""Check model identities and flight pairs, then resample rooms with replacement."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.room_suite import NAMES, ROOT, TRIALS, setting

POLICIES = [f"wp-net-{s}" for s in range(3)]


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, allow_nan=False).encode()).hexdigest()


def check(condition, description):
    if not condition:
        raise ValueError(description)


def verify_protocol(name, protocol, assets, exports=None):
    recipe, asset, lower, geo, flags = setting(name)
    c = protocol
    check(
        c["mode"] == "dynamics"
        and c["policies"] == POLICIES
        and c["max_steps"] == 100
        and c["stop_confirmations"] == 2
        and c["stop_threshold"] == 0.5,
        f"Protocol {name}",
    )
    check(c.get("range_geometry", "splat") == geo and not c.get("sensor_noise"), "Invalid sensor")
    for k in ("approach_stop", "surface_proxy", "braking_band"):
        check(bool(c.get(k)) == ("--" + k.replace("_", "-") in flags), k)
    tof = assets["tof/" + lower + ".pt"]
    check(tof == c["tof_sha256"], "ToF binding")
    for i, p in enumerate(POLICIES):
        s = c["waypoint_services"][p]
        k = f"{asset}/wp-{i}/best.pt"
        ck = (exports / recipe if exports else ROOT / "assets" / asset) / f"wp-{i}"
        sel = read(ck / "selected.json")
        expected = digest(ck / "best.pt") if exports else assets[k]
        check(
            s["seed"] == sel["seed"] == i
            and s["epoch"] == sel["epoch"]
            and s["checkpoint_sha256"] == c["checkpoint_sha256"][p]
            and s["checkpoint_sha256"] in (sel["training_sha256"], sel["sha256"])
            and sel["sha256"] == expected
            and s["tof_sha256"] == tof
            and s["upper"] == ("metric_bc" if name.endswith("-bc") else "metric_jepa")
            and s["planner"] == "tof"
            and s["kind"] == p
            and s.get("tracker") == "copy"
            and s["dual"]
            and s["compass"]
            and s["centered"]
            and not s["shuffle"]
            and s["text_split"] == "benchmark"
            and s["text_sha256"] == s["mirror_sha256"],
            f"Unmatched policy {p} for {name}",
        )


def extract(path):
    p = read(path / "summary.json")["protocol"]
    records = {}
    for line in (path / "episode_results.jsonl").open():
        r = json.loads(line)
        key = (r["scene"], r["episode"], r["policy"])
        stop = r["termination"]
        ok = r["metrics"]["success"]
        check(
            key not in records
            and r["mode"] == "state_dynamics"
            and (stop == "model_stop" or not ok)
            and 0 <= r["steps"] <= 100,
            f"Invalid or duplicate flight {key}",
        )
        label = "S" if ok else {"collision": "C", "model_stop": "F", "max_steps": "T"}[stop]
        initial = fingerprint([r["instruction"], r["poses"][0], r["seed"], r["floor_y_m"]])
        records[key] = (initial, label, float(r["metrics"]["spl"]))
    keys = sorted(records)
    tasks = sorted({k[:2] for k in keys})
    check(
        len(tasks) == 157
        and len({t[0] for t in tasks}) == 45
        and keys == [(*t, p) for t in tasks for p in POLICIES],
        "Incomplete evaluation",
    )
    return {"tasks": tasks, "starts": fingerprint([records[k][0] for k in keys])}, {
        "protocol": p,
        "outcomes": "".join(records[k][1] for k in keys),
        "spl": [records[k][2] for k in keys],
    }


def compare(x, y, design, weights):
    delta = x.astype(float) - y.astype(float)
    totals = weights @ (design @ delta)
    sizes = weights @ design.sum(1)
    ci = np.percentile(100 * totals / sizes, [2.5, 97.5])
    return {
        "delta_pp": round(float(delta.mean() * 100), 3),
        "ci95_pp": ci.round(3).tolist(),
        "wins": int((delta > 0).sum()),
        "losses": int((delta < 0).sum()),
    }


def compute(raw):
    keys = raw["pairing"]["tasks"]
    check(len(keys) == 157 and len(set(map(tuple, keys))) == 157, "Duplicate task")
    ids = np.repeat([t[0] for t in keys], 3)
    names = np.unique(ids)
    check(len(names) == 45, "Not 45 rooms")
    design = (names[:, None] == ids).astype(float)
    rng = np.random.default_rng(231)
    weights = rng.multinomial(45, np.ones(45) / 45, 10000).astype(float)
    results, comparisons, code = {}, {}, {}
    for n, run in raw["runs"].items():
        v = code[n] = np.array(list(run["outcomes"]))
        spl = np.array(run["spl"])
        check(
            len(v) == 471
            and set(v) <= set("SFCT")
            and spl.shape == v.shape
            and np.all((spl >= 0) & (spl <= 1))
            and np.all(spl[v != "S"] == 0),
            "Invalid outcomes",
        )
        results[n] = {
            "success": int(sum(v == "S")),
            "sr": round(float((v == "S").mean()), 6),
            "spl": round(float(spl.mean()), 6),
            "collision": int(sum(v == "C")),
            "false_stop": int(sum(v == "F")),
            "timeout": int(sum(v == "T")),
            "success_by_seed": (v.reshape(-1, 3) == "S").sum(0).tolist(),
        }
    pairs = [(g, g + "-bc") for g in TRIALS]
    pairs += [("paired", "control"), ("paired-bc", "control-bc"), ("paired", "control-bc")]
    pairs += [(g, "splat") for g in ("aligned", "proxy", "band", "hybrid")]
    pairs += [("rate-" + g, g) for g in ("band", "hybrid")]
    for a, b in pairs:
        if not {a, b} <= set(code):
            continue
        comparisons[a + " vs " + b] = {
            k: compare(code[a] == v, code[b] == v, design, weights)
            for k, v in [("success", "S"), ("collision", "C")]
        }
    return {"trials": results, "comparisons": comparisons}


def identity():
    base = ROOT / "assets"
    return {
        str(f.relative_to(base)): digest(f)
        for f in sorted(base.rglob("*"))
        if f.is_file()
        and f.suffix in (".pt", ".npz", ".json")
        and f.relative_to(base).parts[0]
        in {"metric-siglip", "sig-bc", "rate", "rate-bc", "tof", "language"}
    }


def validate(raw, exports=None):
    check(raw["assets"] == identity(), "Published asset mismatch")
    traces = set()
    for n, d in raw["runs"].items():
        verify_protocol(n, d["protocol"], raw["assets"], exports)
        traces.update(s["text_sha256"] for s in d["protocol"]["waypoint_services"].values())
    check(len(traces) == 1, "Different evaluation language cache")
    return compute(raw)


def main(a):
    if a.verify:
        report = read(a.verify)
        check(set(report["runs"]) == set(NAMES), "Incomplete published suite")
        check(validate(report) == report["statistics"], "Statistics mismatch")
    else:
        report = {"assets": identity(), "runs": {}}
        for n in a.trials:
            root = a.results / n
            if a.legacy and n.startswith("splat"):
                root = a.legacy / n.replace("splat", "copy-static-sig")
            pairing, run = extract(root / "eval")
            check(
                report.setdefault("pairing", pairing) == pairing,
                "Changed tasks, seeds or initial poses",
            )
            report["runs"][n] = run
        report["statistics"] = validate(report, a.exports)
        a.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for n, d in report["statistics"]["comparisons"].items():
        print(n, d["success"])
    for n, d in report["statistics"]["trials"].items():
        print(
            n,
            d["success"],
            d["spl"],
            d["collision"],
            d["false_stop"],
            d["timeout"],
            d["success_by_seed"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("/nav/runs/room"))
    p.add_argument("--legacy", type=Path, help="Optional original splat evaluation root")
    p.add_argument("--trials", nargs="+", choices=NAMES, default=NAMES)
    p.add_argument("--exports", type=Path, help="Use retrained models to compute a new report")
    p.add_argument("--output", type=Path, default=Path("/nav/runs/room.json"))
    p.add_argument("--verify", type=Path, nargs="?", const=ROOT / "reports/room.json")
    main(p.parse_args())
