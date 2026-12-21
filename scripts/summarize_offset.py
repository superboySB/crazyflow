"""Audit validation-selected recovery training and quantify the matched view ablations."""

import argparse
import json
import math
from pathlib import Path
from statistics import fmean

from scripts.summarize_room import ROOT, check, digest, read

REPORT = ROOT / "reports/offset.json"
FAMILIES = ("jepa", "bc", "views", "repeat", "repeat-bc", "far", "far-bc")
MEASURES = ("selection", "off_path_m", "offset_drift_m", "start_error_m", "near_error_m")
COMMON = (
    "features",
    "labels",
    "mirror",
    "siglip_text",
    "views",
    "short_routes",
    "steps",
    "lr",
    "epochs",
    "batch",
)


def collect(root):
    rows = {}
    for name in FAMILIES:
        group = []
        for seed in range(3):
            train = root / "upper" / name / f"wp-{seed}"
            export = root / "export" / name / f"wp-{seed}"
            selected = read(train / "selected.json")
            served = read(export / "selected.json")
            check(
                digest(train / "best.pt") == selected["sha256"] == served["training_sha256"]
                and digest(export / "best.pt") == served["sha256"],
                "Changed training or deployment weights",
            )
            group.append(
                {
                    "config": read(train / "config.json"),
                    "epochs": [
                        json.loads(s) for s in (train / "metrics.jsonl").read_text().splitlines()
                    ],
                    "chosen": selected,
                    "export": served,
                }
            )
        rows[name] = group
    return rows


def verify(rows, parents, probe):
    check(set(rows) == set(FAMILIES), "Incomplete ablations")
    protocol = {k: rows["jepa"][0]["config"][k] for k in COMMON}
    check(
        protocol["epochs"] == 4
        and protocol["batch"] == 192
        and protocol["steps"] == 796
        and protocol["lr"] == 0.00012
        and protocol["short_routes"]["train"] == 1164
        and protocol["short_routes"]["windows"] == 38173,
        "Unexpected schedule or split",
    )
    result = {}
    for name, group in rows.items():
        check(len(group) == 3, "Missing seed")
        parent = "bc" if name in ("bc", "repeat-bc", "far-bc") else "jepa"
        for seed, row in enumerate(group):
            cfg, history, choice, export = [
                row[k] for k in ("config", "epochs", "chosen", "export")
            ]
            if name in ("far", "far-bc"):
                check(cfg["far_m"] == 1.5 and cfg["far_ratio"] == 8.0, "Wrong offset balance")
            else:
                check("far_ratio" not in cfg, "Changed control weighting")
            original = read(parents / parent / f"wp-{seed}/selected.json")
            check(
                cfg["parent"] == original["training_sha256"]
                and cfg["adaptation"] == name
                and cfg["kind"] == "metric_" + parent
                and cfg["compass"]
                and cfg["dual"]
                and cfg["centered"]
                and cfg["seed"] == choice["seed"] == export["seed"] == seed
                and {k: cfg[k] for k in COMMON} == protocol,
                "Unmatched parent or protocol",
            )
            check(
                len(history) == 5
                and abs(history[0]["val"]["selection"] - original["val_selection_m"]) < 1e-5,
                "Wrong initialization",
            )
            for i, r in enumerate(history):
                v = r["val"]
                value = 0.5 * v["mean_error_m"] + 0.3 * v["start_error_m"] + 0.2 * v["near_error_m"]
                check(
                    r["seed"] == seed
                    and r["epoch"] == i
                    and r["step"] == i * 199
                    and v["frames"] == 5614
                    and v["episodes"] == 140
                    and abs(v["selection"] - value) < 1e-6
                    and all(math.isfinite(v[k]) and v[k] >= 0 for k in MEASURES)
                    and len(r["losses"]) == (4 if i else 0)
                    and all(math.isfinite(x) for x in r["losses"]),
                    "Wrong validation or epoch",
                )
            best = min(history[1:], key=lambda r: r["val"]["selection"])
            check(
                best["epoch"] == choice["epoch"] == export["epoch"]
                and all(abs(best["val"][k] - choice["val"][k]) < 1e-5 for k in MEASURES)
                and choice["sha256"] == export["training_sha256"]
                and choice["val"]["selection"] == export["val_selection_m"],
                "Wrong epoch selection",
            )
        result[name] = {
            "selected_epochs": [r["chosen"]["epoch"] for r in group],
            "seconds": round(sum(r["epochs"][-1]["seconds"] for r in group), 2),
            "before": {
                k: round(fmean(r["epochs"][0]["val"][k] for r in group), 6) for k in MEASURES
            },
            "after": {
                k: round(fmean(r["chosen"]["val"][k] for r in group), 6)
                for k in (*MEASURES, "next_mse", "shuffled_mse", "copy_mse")
            },
        }
    check(
        probe["far_m"] == 1.5
        and probe["counts"] == {"far": 603, "close": 1077}
        and probe["short_counts"] == {"far": 236, "close": 556}
        and set(probe["models"]) == set(FAMILIES) | {"short-jepa", "short-bc"},
        "Invalid range buckets",
    )
    for name, group in probe["models"].items():
        original = name.startswith("short-")
        family = name.removeprefix("short-")
        check(len(group) == 3, "Missing inference seed")
        for seed, diagnostic in enumerate(group):
            row = rows[family][seed]
            scores = row["epochs"][0]["val"] if original else row["chosen"]["val"]
            avg = (diagnostic["far_m"] * 603 + diagnostic["close_m"] * 1077) / 1680
            subset = (diagnostic["short_far_m"] * 236 + diagnostic["short_close_m"] * 556) / 792
            check(
                all(math.isfinite(v) for v in diagnostic.values())
                and abs(subset - diagnostic["short_off_path_m"]) < 1e-5
                and 0 <= diagnostic["short_far_degrees"] <= 180
                and abs(diagnostic["short_far_bias_m"]) <= diagnostic["short_far_m"] + 1e-5
                and abs(diagnostic["far_bias_m"]) <= diagnostic["far_m"] + 1e-5
                and 0 <= diagnostic["far_degrees"] <= 180
                and abs(avg - diagnostic["off_path_m"]) < 1e-5
                and abs(avg - scores["off_path_m"]) < 1e-5,
                "Invalid offset probe",
            )
        result.setdefault(name, {})["range"] = {
            k: round(fmean(d[k] for d in group), 6) for k in group[0]
        }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify", nargs="?", type=Path, const=REPORT)
    mode.add_argument("--root", type=Path)
    p.add_argument(
        "--parents", type=Path, default=ROOT / "assets/short", help="Parent deployment checkpoints"
    )
    p.add_argument("--out", type=Path, default=Path("/nav/runs/refocus/recovery/offset.json"))
    a = p.parse_args()
    if a.verify:
        data = read(a.verify)
        check(
            data["statistics"] == verify(data["training"], a.parents, data["probe"]),
            "Inconsistent statistics",
        )
    else:
        rows = collect(a.root)
        probe = read(a.root / "offset-probe.json")
        data = {"training": rows, "probe": probe, "statistics": verify(rows, a.parents, probe)}
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")
    print(json.dumps(data["statistics"], indent=2))


if __name__ == "__main__":
    main()
