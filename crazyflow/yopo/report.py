"""Check paired YOPO reports and compute episode-level comparisons."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np

POLICIES = ("policy", "original")
OUTCOMES = ("success", "collision", "timeout")
METRICS = ("center", "sphere")
BASELINE_SHA = "09ec31094ed83e09702efc1facf18076564ebbe1afc164960c41036e16ba229f"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def paired(report):
    """Validate pairing and recompute counts, including time-zero contacts and timeouts."""
    rows = report["rows"]
    n = len(rows)
    check(n == report["episodes"] == report["completed"] and n > 0, "incomplete report")
    check(report["models"]["original"] == BASELINE_SHA, "unexpected original model")
    check(report["arrival_radius_m"] == 5 and report["envelope_radius_m"] == 0.322, "radii")
    start = rows[0]["seed"]
    check([r["seed"] for r in rows] == list(range(start, start + n)), "non-consecutive seeds")
    check(len({r["map_sha256"] for r in rows}) == n, "repeated map")
    for row in rows:
        a, b = row["policy"], row["original"]
        check(a["initial_sha256"] == b["initial_sha256"], "different initial observations")
        for metric in METRICS:
            check(
                (a["first_contact_s"][metric] == 0) == (b["first_contact_s"][metric] == 0),
                "different initial collisions",
            )
        for model in POLICIES:
            r = row[model]
            check(0 <= r["seconds"] <= report["timeout_s"], "invalid duration")
            check(
                np.isfinite(r["distance_to_goal_m"]) and r["distance_to_goal_m"] >= 0,
                "invalid final distance",
            )
            for metric in METRICS:
                t = r["first_contact_s"][metric]
                if t is not None:
                    check(0 <= t <= r["seconds"], "out-of-range first contact")
                    expected = "collision"
                elif r["distance_to_goal_m"] < report["arrival_radius_m"]:
                    expected = "success"
                else:
                    check(r["seconds"] == report["timeout_s"], "premature stop")
                    expected = "timeout"
                check(r[metric] == expected, f"invalid outcome for seed {row['seed']}")
            if r["center"] == "collision":
                check(
                    r["sphere"] == "collision"
                    and r["first_contact_s"]["sphere"] <= r["first_contact_s"]["center"],
                    "center hit without sphere contact",
                )

    summary = {}
    for metric in METRICS:
        for name in POLICIES:
            counts = {v: sum(r[name][metric] == v for r in rows) for v in OUTCOMES}
            check(counts == report["summary"][name][metric], "wrong summary counts")
        a, b = np.array([[r[k][metric] == "success" for r in rows] for k in POLICIES])
        times = {
            k: [r[k]["seconds"] for r, ok in zip(rows, a & b, strict=True) if ok] for k in POLICIES
        }
        summary[metric] = dict(
            episodes=n,
            initial_hits=sum(r["policy"]["first_contact_s"][metric] == 0 for r in rows),
            policy_success=int(a.sum()),
            original_success=int(b.sum()),
            both_success=int((a & b).sum()),
            only_policy=int((a & ~b).sum()),
            only_original=int((b & ~a).sum()),
            both_failed=int((~a & ~b).sum()),
            delta_pp=round(100 * (a.sum().item() - b.sum().item()) / n, 2),
            median_s_on_common_success={k: median(v) if v else None for k, v in times.items()},
        )
        if "straight_line_hit" in rows[0]:
            summary[metric]["straight_hits"] = sum(r["straight_line_hit"][metric] for r in rows)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    for path in parser.parse_args().files:
        print(path)
        print(json.dumps(paired(json.loads(path.read_text())), indent=2))
