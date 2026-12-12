"""Join training diagnostics to matched outcomes and audit denominators before comparison."""

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np

EVAL = {
    "pilot": "pilot-eval",
    "replica": "replica-eval",
    "sun-check": "sun-check-eval",
    "confirm": "eval1",
    "small": "small-eval",
    "sun": "sun-eval",
    "weak": "weak-eval",
    "aligned": "aligned-eval",
    "aligned-low": "aligned-low-eval",
}
MEASURES = (
    "rate_pct",
    "collision_pct",
    "mean_return",
    "velocity_r2",
    "clearance_r2",
    "distance_r2",
    "excitation",
    "command_mse",
    "copy_mse",
    "future_mse",
    "last100_bridge",
)


def read(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    cols = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=cols, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_runs(root, selected):
    runs, outcomes, settings = [], {}, {}
    for group in selected:
        source, ev = root / group, root / EVAL[group]
        args, protocol = read(source / "args.json"), read(ev / "args.json")
        # Keep the historical observed-history run identifiable in a replay.
        if group in ("sun", "weak"):
            assert args.get("obs_history", True)
            args["obs_history"] = True
        settings[group] = dict(train=args, eval=protocol)
        worlds = protocol["worlds"]
        expected = {
            f"{teacher}-{seed}-{mode}"
            for teacher in args["teachers"]
            for seed in args["seeds"]
            for mode in args["modes"]
        }
        if protocol["teachers"]:
            expected.update(("ppo", "appo"))
        if {f.stem for f in ev.glob("*.json") if f.name != "args.json"} != expected:
            raise ValueError(f"incomplete or mismatched results for {group}")
        pool = {"pilot": "pilot", "replica": "replica", "sun-check": "replica"}.get(group, "main")
        if pool == "replica" and not protocol.get("common_noise"):
            raise ValueError("replication requires per-step random keys")
        with np.load(ev / "initial.npz") as initial:
            for k in initial.files:
                value = initial[k]
                key = pool + "/" + k
                if key in outcomes:
                    np.testing.assert_array_equal(outcomes[key], value)
                outcomes[key] = value
        for name in sorted(expected):
            path = source / f"{name}.json"
            if name in ("ppo", "appo"):
                meta = dict(teacher=name, variant="teacher", seed=None)
            else:
                meta = read(path)
                assert f"{meta['teacher']}-{meta['seed']}-{meta['variant']}" == name
                if meta["variant"] in ("intact", "sadl"):
                    meta.setdefault("history", "obs")
                else:
                    meta.pop("history", None)
                meta["model_sha256"] = hashlib.sha256(
                    path.with_suffix(".npz").read_bytes()
                ).hexdigest()
            summary = read(ev / f"{name}.json")
            with np.load(ev / f"{name}.npz") as raw:
                result = raw["outcome"]
                for field in raw.files:
                    outcomes[f"{group}/{name}/{field}"] = raw[field]
                assert np.isfinite(raw["score"]).all()
                assert (raw["steps"] > 0).all() and (raw["steps"] <= 1200).all()
                np.testing.assert_allclose(raw["score"].mean(), summary["mean_return"])
            assert result.shape == (worlds,) and summary["episodes"] == worlds
            assert set(np.unique(result)) <= set(range(5))
            for idx, kind in enumerate(("timeout", "success", "collision", "unstable", "invalid")):
                assert (result == idx).sum() == summary[kind]
            runs.append(
                dict(
                    group=group,
                    model=name,
                    **meta,
                    **summary,
                    rate_pct=100 * summary["success"] / worlds,
                    collision_pct=100 * summary["collision"] / worlds,
                )
            )
    return runs, outcomes, settings


def compare(runs, outcomes):
    groups = {}
    for row in runs:
        tag = row["group"], row["teacher"], row["variant"]
        groups.setdefault(tag, []).append(row)
        if row["variant"] == "teacher":
            continue
        ref = (
            "confirm" if row["group"] in ("sun", "weak", "aligned", "aligned-low") else row["group"]
        )
        if row["group"] == "sun-check":
            ref = "replica"
        model = row["model"]
        meta = f"{row['teacher']}-{row['seed']}-bc"
        active = outcomes[f"{row['group']}/{model}/outcome"] == 1
        control = outcomes[f"{ref}/{meta}/outcome"] == 1
        row.update(
            wins=int((active & ~control).sum()),
            losses=int((~active & control).sum()),
            delta_pp=100 * float(active.mean() - control.mean()),
        )
    rows = []
    for (group, teacher, variant), subset in groups.items():
        merged = dict(
            group=group,
            teacher=teacher,
            variant=variant,
            models=len(subset),
            successes=sum(r["success"] for r in subset),
            episodes=sum(r["episodes"] for r in subset),
        )
        for k in MEASURES:
            if all(r.get(k) is not None for r in subset):
                merged[k] = statistics.mean(r[k] for r in subset)
        if variant != "teacher":
            diff = [r["delta_pp"] for r in subset]
            merged.update(
                delta_pp=statistics.mean(diff),
                sd_pp=statistics.stdev(diff) if len(diff) > 1 else None,
                better_seeds=sum(v > 0 for v in diff),
                wins=sum(r["wins"] for r in subset),
                losses=sum(r["losses"] for r in subset),
            )
        rows.append(merged)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--groups", nargs="+", choices=list(EVAL), default=list(EVAL))
    args = parser.parse_args()
    if {"sun", "weak", "aligned", "aligned-low"}.intersection(
        args.groups
    ) and "confirm" not in args.groups:
        parser.error("include confirm for the paired BC scores")
    if "sun-check" in args.groups and "replica" not in args.groups:
        parser.error("include replica for sun-check BC scores")
    runs, outcomes, settings = load_runs(args.root, args.groups)
    rows = compare(runs, outcomes)
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "summary.csv", rows)
    write_csv(args.output / "runs.csv", runs)
    np.savez_compressed(args.output / "episodes.npz", **outcomes)
    (args.output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    for row in rows:
        print(
            "{group:7} {teacher:5} {variant:9} {successes:4}/{episodes:4} {rate_pct:6.2f}%".format(
                **row
            )
        )


if __name__ == "__main__":
    main()
