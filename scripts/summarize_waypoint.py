"""Paired closed-loop comparisons for RGB waypoint tracking and four-view local policies."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from scale_nav.data import load_benchmark
from scripts.summarize_full import NAMES, SEEDS, aggregate, load, validate_run

MODES = ("wp", "wp-brake", "wp-net", "wp-tof", "wp-shuffle")
PAIRS = (
    ("wp", "sig-umt"),
    ("wp", "wp-shuffle"),
    ("wp-brake", "wp"),
    ("wp-net", "wp"),
    ("wp-tof", "wp"),
    ("wp-tof", "wp-brake"),
    ("wp-tof", "wp-net"),
    ("wp-tof", "sig-umt"),
    ("wp-net", "sig-umt"),
    ("wp", "supervised"),
    ("wp-net", "supervised-net"),
    ("supervised-net", "supervised"),
    ("supervised-net", "sig-umt"),
)


def lines(path):
    with path.open() as stream:
        yield from map(json.loads, stream)


def selected(root, full, seed, kind="endpoint_jepa"):
    folder = root / f"wp-{seed}"
    config = load(folder / "config.json")
    ref = load(full / f"sig-umt-{seed}" / "config.json")
    choice = load(folder / "selected.json")
    epochs = list(lines(folder / "metrics.jsonl"))
    best = min(epochs, key=lambda r: r["val"]["selection"])
    if (
        config["kind"] != kind
        or config["seed"] != seed
        or choice["seed"] != seed
        or choice["epoch"] != best["epoch"]
        or len(epochs) != 6
        or config["steps"] != 4248
        or epochs[-1]["step"] != 4248
        or choice["val"]["frames"] != 5614
        or choice["val"]["episodes"] != 140
        or config["train_episodes"] != 2460
        or config["train_scenes"] != 618
        or config["validation_scenes"] != 32
        or any(
            config[k] != ref[k]
            for k in (
                "pretrain_sha256",
                "labels_sha256",
                "feature_manifest_sha256",
                "text_sha256",
                "windows",
            )
        )
    ):
        raise ValueError("Training, selection or reference inputs differ")
    if kind == "endpoint_supervised":
        base = load(root.parent / f"wp-{seed}" / "config.json")
        if config != {**base, "kind": kind}:
            raise ValueError("Unmatched supervised ablation")
        for epoch in epochs:
            loss = epoch["train"]
            np.testing.assert_allclose(
                loss["loss"], 4 * loss["waypoint"] + loss["start"] + loss["stop"], rtol=1.0e-5
            )
    np.testing.assert_allclose(choice["val"]["selection"], best["val"]["selection"], atol=1e-5)
    return choice


def load_trials(root, expected, selected_runs, modes=MODES, seeds=SEEDS):
    folder = root / "eval"
    names = [f"{mode}-{s}" for mode in modes for s in seeds]
    scores, protocol = validate_run(folder, expected, names)
    for mode in modes:
        uses = mode in ("wp-tof", "wp-brake", "wp-net")
        for seed in seeds:
            tag = f"{mode}-{seed}"
            weights = selected_runs[seed]
            meta = protocol["waypoint_services"][tag]
            if (
                meta["kind"] != tag
                or meta["text_split"] != "benchmark"
                or meta["seed"] != seed
                or meta["epoch"] != weights["epoch"]
                or meta["checkpoint_sha256"] != weights["sha256"]
                or protocol["checkpoint_sha256"][tag] != weights["sha256"]
                or meta["planner"] != ("tof" if uses else "direct")
                or meta["tof_sha256"] != (protocol["tof_sha256"] if uses else None)
            ):
                raise ValueError(f"Mismatched service for {tag}")
    if len(protocol["tof_sha256"]) != 64:
        raise ValueError("Missing local controller hash")
    for row in lines(folder / "episode_results.jsonl"):
        name = row["policy"]
        mode = name.rsplit("-", 1)[0]
        use = mode in ("wp-tof", "wp-net", "wp-brake")
        item = scores[name][row["scene"], row["episode"]]
        changed = 0
        for cmd in row["commands"]:
            if ("tof_min_m" in cmd) != use or not np.isfinite(cmd["waypoint"]).all():
                raise ValueError("Unexpected sensor or waypoint")
            if use:
                limits = np.array(cmd["tof_min_m"])
                if limits.shape != (4,) or not ((limits >= 0) & (limits <= 4)).all():
                    raise ValueError("Invalid sensor reading")
            delta = np.subtract(cmd["model_action3"], cmd["base"])
            if not np.isfinite(delta).all():
                raise ValueError("Non-finite command")
            changed += int(np.max(np.abs(delta)) > 1.0e-6)
        if changed and not use:
            raise ValueError("Unexpected controller intervention")
        item["changed"] = changed
        item["distant_collision"] = (
            None
            if not use
            else int(
                row["termination"] == "collision" and min(row["commands"][-1]["tof_min_m"]) > 0.5
            )
        )
        item["initial"] = row["commands"][0]["waypoint"]
    for row in lines(folder / "episode_reach.jsonl"):
        item = scores[row["policy"]][row["scene"], row["episode"]]
        if (
            "reached" in item
            or row["actual_success"] != item["sr"]
            or row["termination"] != item["termination"]
            or row["steps"] != item["steps"]
            or item["sr"] > row["decision_only_success"]
        ):
            raise ValueError("Invalid STOP audit")
        item["reached"] = int(row["decision_only_success"])
    for seed in seeds:
        if "wp" not in modes:
            continue
        ref = scores[f"wp-{seed}"]
        for mode in ("wp-net", "wp-tof", "wp-brake"):
            if mode not in modes:
                continue
            current = scores[f"{mode}-{seed}"]
            np.testing.assert_allclose(
                [current[k]["initial"] for k in expected],
                [ref[k]["initial"] for k in expected],
                atol=1e-5,
            )
    return scores, protocol["tof_sha256"]


def stats(items):
    summary = aggregate(items)
    if summary["stops"] + summary["timeout"] + summary["collisions"] != len(items):
        raise ValueError("Unexpected termination")
    summary.update(
        false_stops=summary["stops"] - summary["successes"],
        collision_rate=summary["collisions"] / len(items),
    )
    if "changed" in items[0]:
        summary.update(
            reached=sum(x["reached"] for x in items),
            episodes_changed=sum(x["changed"] > 0 for x in items),
            actions_changed=sum(x["changed"] for x in items),
            actions=sum(x["steps"] for x in items),
            collisions_all_tof_over_half_m=sum(x["distant_collision"] for x in items)
            if items[0].get("distant_collision") is not None
            else None,
        )
    return summary


def paired(a, b, keys, weights, index):
    """Matched seed and episode. The unit resampled is an entire scene."""
    changes = []
    counts = {
        "won": 0,
        "lost": 0,
        "avoided_collisions": 0,
        "new_collisions": 0,
        "collision_to_success": 0,
    }
    for aa, bb in zip(a, b, strict=True):
        delta = []
        for key in keys:
            x, y = aa[key], bb[key]
            c, d = int(x["termination"] == "collision"), int(y["termination"] == "collision")
            counts["won"] += int(x["sr"] > y["sr"])
            counts["lost"] += int(x["sr"] < y["sr"])
            counts["avoided_collisions"] += int(c < d)
            counts["new_collisions"] += int(c > d)
            counts["collision_to_success"] += d * x["sr"]
            delta.append([x["sr"] - y["sr"], x["spl"] - y["spl"], c - d])
        changes.append(delta)
    diffs = np.mean(changes, axis=0)
    result = {"pairs": counts}
    for col, metric in enumerate(("sr", "spl", "collision_rate")):
        totals = np.bincount(index, weights=diffs[:, col])
        samples = (weights @ totals) / (weights @ np.bincount(index))
        result[metric] = {
            "delta": float(diffs[:, col].mean()),
            "ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
        }
    return result


def summarize(source, root, full, output):
    benchmark = load_benchmark(source)
    expected = {(e["scene_id"], e["episode_id"]): e["instruction"] for e in benchmark["episodes"]}
    keys = sorted(expected)
    if len(keys) != 157 or len({k[0] for k in keys}) != 45:
        raise ValueError("Wrong test split")
    choices = [selected(root, full, s) for s in SEEDS]
    scored, local_sha = load_trials(root, expected, choices)
    trials = {mode: [scored[f"{mode}-{s}"] for s in SEEDS] for mode in MODES}
    control = root / "regression"
    baseline = [selected(control, full, s, "endpoint_supervised") for s in SEEDS]
    raw, sha = load_trials(control, expected, baseline, ("wp", "wp-net"))
    if sha != local_sha:
        raise ValueError("Different ToF weights")
    for suffix in ("", "-net"):
        trials[f"supervised{suffix}"] = [raw[f"wp{suffix}-{s}"] for s in SEEDS]
    for seed in SEEDS:
        ref, cfg = validate_run(full / f"eval-{seed}", expected, [f"{n}-{seed}" for n in NAMES])
        for model in ("sig-umt", "sim-bc", "sim-jepa"):
            label = f"{model}-{seed}"
            if cfg["checkpoint_sha256"][label] != load(full / label / "selected.json")["sha256"]:
                raise ValueError("Wrong comparison model")
            trials.setdefault(model, []).append(ref[label])
    teacher, _ = validate_run(full / "teacher", expected, ["teacher"])
    trials["teacher"] = [teacher["teacher"]]
    runs = []
    for mode, repeats in trials.items():
        for i, r in enumerate(repeats):
            np.testing.assert_allclose(
                [r[k]["ref_m"] for k in keys],
                [teacher["teacher"][k]["ref_m"] for k in keys],
                atol=1e-4,
            )
            runs.append(
                {"name": mode, "seed": i if mode != "teacher" else None, **stats(list(r.values()))}
            )
    models = {
        mode: stats([x for r in repeats for x in r.values()]) for mode, repeats in trials.items()
    }
    scenes, index = np.unique([k[0] for k in keys], return_inverse=True)
    weights = np.random.default_rng(231).multinomial(
        len(scenes), np.full(len(scenes), 1 / len(scenes)), size=10000
    )
    pairs = {f"{x} minus {y}": paired(trials[x], trials[y], keys, weights, index) for x, y in PAIRS}
    tof = load(root / "tof/validation.json")
    track = list(lines(root / "tof/training.jsonl"))
    if (
        tof["selected_step"]
        != min(track, key=lambda x: x["validation"]["planner"]["mean_cost"])["step"]
        or track[-1]["step"] != tof["config"]["steps"]
        or tof["synthetic_holdout"]["samples"] != 32768
    ):
        raise ValueError("Inconsistent local controller selection")
    result = {
        "models": models,
        "pairs": pairs,
        "runs": runs,
        "selected": choices,
        "supervised": baseline,
        "tof_sha256": local_sha,
        "tof_training": tof,
        "sensor_checks": load(root / "tof-check.json"),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "waypoint.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    with (output / "waypoint.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(runs[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(runs)
    print(json.dumps(models, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "root", "full", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    summarize(args.source, args.root, args.full, args.output)
