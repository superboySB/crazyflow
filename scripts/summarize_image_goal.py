"""Verify both image-goal trials and summarize paired tests on held-out scenes."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from scale_nav.data import load_benchmark
from scripts.summarize_full import SEEDS, aggregate, load, validate_run

VISIONS = ("resnet", "siglip", "dinov2")
MODES = ("eval", "proximity-test")
NAMES = [f"{v}-{s}" for v in VISIONS for s in SEEDS]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def training(folder, calibration):
    cfg = load(folder / "config.json")
    best = load(folder / "selected.json")
    scores = [json.loads(s) for s in (folder / "metrics.jsonl").read_text().splitlines()]
    val = best["val"]
    if not (
        f"{cfg['variant']}-{cfg['seed']}" == folder.name
        and best["variant"] == cfg["variant"]
        and best["seed"] == cfg["seed"]
        and not cfg["text_input"]
        and not cfg["internet_pretraining"]
        and cfg["kind"] == "visual_intact"
        and cfg["target"] == "single_final_frame"
        and cfg["feature_manifest_sha256"] == calibration["feature_manifest_sha256"]
        and cfg["train_scenes"] == 618
        and cfg["val_scenes"] == 32
        and cfg["train_episodes"] == best["train"]["episodes"] == 2460
        and cfg["val_episodes"] == val["episodes"] == 140
        and cfg["steps"] == scores[-1]["step"] == 4248
        and [r["epoch"] for r in scores] == list(range(1, 7))
        and best["epoch"] == min(scores, key=lambda r: r["val"]["normalized_mae"])["epoch"]
        and val["normalized_mae"] == scores[best["epoch"] - 1]["val"]["normalized_mae"]
        and val["actions"] == 5474
        and val["swap_actions"] == 5178
    ):
        raise ValueError(f"Wrong split, model or checkpoint choice in {folder}")
    return {
        "sha256": best["sha256"],
        "epoch": best["epoch"],
        "trainable": cfg["trainable"],
        "train_mae": best["train"]["normalized_mae"],
        **{
            k: val[k]
            for k in (
                "normalized_mae",
                "stop_precision",
                "stop_recall",
                "original_mae_on_swappable",
                "swapped_goal_mae",
                "swapped_goal_prediction_change",
                "zero_history_prediction_change",
                "current_as_goal_stop",
            )
        },
    }


def verified_scores(folder, expected, hashes, manifest, calibration, models):
    scored, cfg = validate_run(folder, expected, NAMES)
    if (
        cfg.get("text_split") != "image_goal"
        or cfg["goal_manifest_sha256"] != manifest
        or cfg.get("visual_stop_sha256") != calibration
        or cfg["checkpoint_sha256"] != {name: info["sha256"] for name, info in models.items()}
    ):
        raise ValueError(f"Wrong goal pack, calibration or checkpoints in {folder}")
    with (folder / "episode_results.jsonl").open() as stream:
        for row in map(json.loads, stream):
            item = scored[row["policy"]][row["scene"], row["episode"]]
            item["predictions"] = np.asarray([c["model_action3"] for c in row["commands"]]).reshape(
                -1, 3
            )
            item["peak_stop"] = max(row["stop_probabilities"])
            if (
                len(item["predictions"]) != item["steps"]
                or not np.isfinite(item["predictions"]).all()
            ):
                raise ValueError("Invalid action trace")
            if row["goal_sha256"] != hashes[row["scene"], row["episode"]]:
                raise ValueError("Mismatched image")
    with (folder / "episode_reach.jsonl").open() as stream:
        for row in map(json.loads, stream):
            item = scored[row["policy"]][row["scene"], row["episode"]]
            if (
                "hit" in item
                or row["actual_success"] != item["sr"]
                or row["termination"] != item["termination"]
                or row["steps"] != item["steps"]
                or item["sr"] > row["decision_only_success"]
                or row["start_success"]
            ):
                raise ValueError("Inconsistent STOP diagnostic")
            item["hit"] = int(row["decision_only_success"])
    return scored


def stats(items):
    report = aggregate(items)
    hits = sum(r["hit"] for r in items)
    if report["stops"] + report["timeout"] + report["collisions"] != len(items):
        raise ValueError("Unrecognized termination")
    return {
        **report,
        "reached": hits,
        "reach_rate": hits / len(items),
        "failed_stops": report["stops"] - report["successes"],
        "missed": hits - report["successes"],
        "peak_stop": max(r["peak_stop"] for r in items),
        "stopped_at_step_one": sum(
            r["steps"] == 1 and r["termination"] == "model_stop" for r in items
        ),
    }


def compare_predictions(first, second):
    count = 0
    maximum = 0.0
    for tag in first:
        for key, baseline in first[tag].items():
            a = baseline["predictions"]
            b = second[tag][key]["predictions"]
            n = min(len(a), len(b))
            count += n
            maximum = max(maximum, float(np.max(np.abs(a[:n] - b[:n]), initial=0)))
    return {"steps": count, "max_absolute_difference": maximum}


def paired(first, second, keys, vision):
    """Average over three matched seeds per task, then bootstrap whole scenes."""
    labels, index = np.unique([k[0] for k in keys], return_inverse=True)
    n = len(labels)
    weights = np.random.default_rng(231).multinomial(n, np.full(n, 1 / n), size=10000)
    denominators = weights @ np.bincount(index)
    result = {}
    for metric in ("sr", "spl", "hit"):
        rows = []
        for seed in SEEDS:
            tag = f"{vision}-{seed}"
            rows.append([second[tag][k][metric] - first[tag][k][metric] for k in keys])
        diff = np.mean(rows, axis=0)
        values = (weights @ np.bincount(index, weights=diff)) / denominators
        result[metric] = {
            "delta": float(diff.mean()),
            "ci95": np.quantile(values, [0.025, 0.975]).tolist(),
        }
    return result


def summarize(source, root, goals, output):
    expected = {
        (e["scene_id"], e["episode_id"]): e["instruction"]
        for e in load_benchmark(source)["episodes"]
    }
    keys = sorted(expected)
    manifest = load(goals / "manifest.json")
    manifest_sha = digest(goals / "manifest.json")
    hashes = {(r["scene"], r["episode"]): r["sha256"] for r in manifest["rows"]}
    calibration = load(root / "proximity.json")
    stop_sha = digest(root / "proximity.json")
    if not (
        len(keys) == len(manifest["rows"]) == 157
        and hashes.keys() == expected.keys()
        and calibration["split"] == "simulation-val"
        and calibration["frames"] == 5614
        and calibration["episodes"] == 140
        and calibration["scenes"] == 32
        and calibration["radius_m"] == 0.75
    ):
        raise ValueError("Incomplete goal manifest or wrong calibration data")
    models = {tag: training(root / tag, calibration) for tag in NAMES}
    probe = load(root / "validation_stop.json")
    for tag, model in models.items():
        row = probe[tag]
        if row["sha256"] != model["sha256"] or [
            row[k]["n"] for k in ("endpoint", "near_other", "far")
        ] != [140, 1705, 3769]:
            raise ValueError("STOP validation mismatch")
        for name in ("endpoint", "near_other", "far"):
            model[f"validation_stops_{name}"] = row[name]["stops"]
    scores = {}
    groups = {}
    runs = []
    for mode in MODES:
        scores[mode] = verified_scores(
            root / mode,
            expected,
            hashes,
            manifest_sha,
            None if mode == "eval" else stop_sha,
            models,
        )
        groups[mode] = {}
        for v in VISIONS:
            combined = []
            for seed in SEEDS:
                tag = f"{v}-{seed}"
                rows = [scores[mode][tag][k] for k in keys]
                combined.extend(rows)
                runs.append({"mode": mode, "vision": v, "seed": seed, **models[tag], **stats(rows)})
            groups[mode][v] = stats(combined)
    result = {
        "tasks": len(keys),
        "scenes": len({k[0] for k in keys}),
        "goal_manifest_sha256": manifest_sha,
        "unique_images": len(set(hashes.values())),
        "common_prefix": compare_predictions(scores[MODES[0]], scores[MODES[1]]),
        "visual_stop_sha256": stop_sha,
        "calibration": calibration,
        "validation_stop": probe,
        "runs": runs,
        "groups": groups,
        "proximity_minus_learned": {
            v: paired(scores[MODES[0]], scores[MODES[1]], keys, v) for v in VISIONS
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "image_goal.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    with (output / "image_goal.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(runs[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(runs)
    print(json.dumps(groups, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "root", "goals", "output"):
        parser.add_argument("--" + field, required=True, type=Path)
    args = parser.parse_args()
    summarize(args.source, args.root, args.goals, args.output)
