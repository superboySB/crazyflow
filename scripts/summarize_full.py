"""Verify per-seed checkpoints and complete paired tests. Aggregate with scene-level resampling."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from scale_nav.data import load_benchmark, load_episodes

NAMES = ("nav0", "nav1", "nav2", "sig-umt", "dino-sig", "nav3", "sim-bc", "sim-jepa")
SEEDS = (0, 1, 2)
PAIRS = [
    ("nav1", "nav0"),
    ("sig-umt", "nav2"),
    ("nav3", "dino-sig"),
    ("nav2", "nav0"),
    ("sig-umt", "nav1"),
    ("dino-sig", "nav0"),
    ("nav3", "nav1"),
    ("nav0", "sim-jepa"),
    ("sim-jepa", "sim-bc"),
    ("nav0", "sim-bc"),
    ("sig-umt", "nav3"),
    ("sig-umt", "sim-bc"),
    ("nav3", "sim-bc"),
]


def load(path):
    return json.loads(path.read_text())


def aggregate(rows):
    stop = Counter(x["termination"] for x in rows)
    n = len(rows)
    return {
        "episodes": n,
        "successes": sum(x["sr"] for x in rows),
        "sr": float(np.mean([x["sr"] for x in rows])),
        "spl": float(np.mean([x["spl"] for x in rows])),
        "stops": sum(v for k, v in stop.items() if k.startswith("model_")),
        "collisions": stop["collision"],
        "timeout": stop["max_steps"],
        "mean_steps": float(np.mean([x["steps"] for x in rows])),
        "mean_final_distance_m": float(np.mean([x["distance"] for x in rows])),
    }


def validate_run(folder, expected, models):
    report = load(folder / "summary.json")
    cfg = report["protocol"]
    if (
        report["scope"] != "full"
        or report["episodes"] != 157
        or report["scenes"] != 45
        or set(report["policies"]) != set(models)
        or cfg["mode"] != "dynamics"
        or cfg["max_steps"] != 100
    ):
        raise ValueError(f"Incomplete or different evaluation in {folder}")
    if "teacher" not in models and (cfg["stop_confirmations"] != 2 or cfg["stop_threshold"] != 0.5):
        raise ValueError("Different student STOP settings")
    results = {name: {} for name in models}
    with (folder / "episode_results.jsonl").open() as f:
        for row in map(json.loads, f):
            key = (row["scene"], row["episode"])
            name = row["policy"]
            if key not in expected or key in results[name] or row["instruction"] != expected[key]:
                raise ValueError("Unexpected, duplicate or modified task")
            m = row["metrics"]
            reason = row["termination"]
            ok = int(m["success"])
            if (
                (ok and not reason.startswith("model_"))
                or not 0 <= m["spl"] <= ok
                or not row["stabilized_virtual_camera"]
            ):
                raise ValueError("Invalid success, SPL or camera")
            results[name][key] = {
                "sr": ok,
                "spl": m["spl"],
                "termination": reason,
                "steps": row["steps"],
                "distance": m["final_distance_m"],
                "ref_m": m["reference_distance_m"],
            }
    for name, items in results.items():
        if items.keys() != expected.keys():
            raise ValueError(f"Missing tasks for {name}")
        stats = aggregate(list(items.values()))
        for field in ("sr", "spl", "successes", "collisions"):
            np.testing.assert_allclose(stats[field], report["policies"][name][field])
    return results, cfg


def offline(folder, label, seed, sha, std=None):
    selected = load(folder / "selected.json")
    config = load(folder / "config.json")
    check = load(folder / "generalization.json")
    scores = [json.loads(x) for x in (folder / "metrics.jsonl").read_text().splitlines()]
    best = min(scores, key=lambda x: x["val"]["normalized_mae"])
    val = selected["val"]
    if not (
        selected["label"] == label
        and selected["seed"] == seed
        and selected["sha256"] == sha == check["sha256"]
        and config["steps"] == scores[-1]["step"] == 4248
        and len(scores) == 6
        and selected["epoch"] == best["epoch"]
        and val["episodes"] == 140
        and check["train"]["actions"] == 95427
        and check["validation"]["actions"] == val["actions"] == 5474
        and config["train_scenes"] == 618
        and len(val["scene_episode_mae"]) == config["validation_scenes"] == 32
    ):
        raise ValueError(f"Training coverage or checkpoint mismatch in {folder}")
    np.testing.assert_allclose(
        check["validation"]["normalized_mae"], val["normalized_mae"], atol=1e-5
    )
    keys = (
        "normalized_mae",
        "first_normalized_mae",
        "repeat_previous_mae",
        "always_zero_mae",
        "seen_command_mae",
        "unseen_command_mae",
        "other_command_normalized_mae",
        "zero_history_normalized_mae",
        "shift_image_normalized_mae",
        "stop_precision",
        "stop_recall",
        "effective_rank",
    )
    result = {key: val[key] for key in keys}
    if std is not None:
        for probe in ("other_command", "zero_history", "shift_image"):
            # Expected absolute change of the prediction itself, normalized by training scales.
            result[probe + "_prediction_change"] = float(
                np.mean(val[probe + "_delta_m_m_rad"] / std)
            )
    for name, value in zip(["forward_m", "right_m", "yaw_rad"], val["mae_m_m_rad"], strict=True):
        result[name] = value
    if label in NAMES[:6]:
        pretrain = load(folder / "pretrain-config.json")
        trace = [
            json.loads(x) for x in (folder / "pretrain-metrics.jsonl").read_text().splitlines()
        ]
        if pretrain["train_segments"] != 18184 or len(trace) != 14 or trace[-1]["step"] != 2002:
            raise ValueError("Incomplete internet pretraining")
        result["internet_top1"] = trace[-1]["validation"]["top1_same_instruction"]
    return {
        "sha256": sha,
        "epoch": selected["epoch"],
        "trainable": config["trainable"],
        "train_mae": check["train"]["normalized_mae"],
        **result,
    }


def scene_intervals(scores, scenes, resamples=10000):
    """Pair by task, average seeds first, then resample whole scenes with replacement."""
    labels, index = np.unique(scenes, return_inverse=True)
    rng = np.random.default_rng(231)
    weights = rng.multinomial(len(labels), np.full(len(labels), 1 / len(labels)), size=resamples)
    denominators = weights @ np.bincount(index)

    def interval(diff):
        sums = np.bincount(index, weights=diff)
        replicas = (weights @ sums) / denominators
        return {
            "delta": float(diff.mean()),
            "ci95": np.quantile(replicas, [0.025, 0.975]).tolist(),
            "better_scenes": int((sums > 1e-8).sum()),
            "worse_scenes": int((sums < -1e-8).sum()),
        }

    comparisons = {}
    for metric in ("sr", "spl"):
        means = {
            k: np.array([[task[metric] for task in repeat] for repeat in rows]).mean(0)
            for k, rows in scores.items()
        }
        deltas = {f"{a} minus {b}": means[a] - means[b] for a, b in PAIRS}
        deltas["UMT5 minus SigLIP"] = np.mean([means[a] - means[b] for a, b in PAIRS[:3]], axis=0)
        for kind in NAMES:
            deltas[f"teacher minus {kind}"] = means["teacher"] - means[kind]
        comparisons[metric] = {k: interval(v) for k, v in deltas.items()}
    return comparisons


def summarize(source, root, out):
    expected = {
        (e["scene_id"], e["episode_id"]): e["instruction"]
        for e in load_benchmark(source)["episodes"]
    }
    targets = {
        (e["scene_id"], e["episode_id"]): e["target_mode"]
        for e in load_benchmark(source)["episodes"]
    }
    std = (
        np.concatenate([e.actions for e in load_episodes(source, split="train")])
        .astype(np.float64)
        .std(0)
    )
    keys = sorted(expected)
    if len(keys) != 157 or len({k[0] for k in keys}) != 45:
        raise ValueError("Expected full held-out benchmark")
    scores = {k: [] for k in [*NAMES, "teacher"]}
    runs = []
    for seed in SEEDS:
        labels = [f"{k}-{seed}" for k in NAMES]
        results, cfg = validate_run(root / f"eval-{seed}", expected, labels)
        for name, label in zip(NAMES, labels, strict=True):
            observations = [results[label][k] for k in keys]
            scores[name].append(observations)
            info = offline(root / label, name, seed, cfg["checkpoint_sha256"][label], std)
            runs.append({"name": name, "seed": seed, **info, **aggregate(observations)})
    teacher, _ = validate_run(root / "teacher", expected, ["teacher"])
    scores["teacher"].append([teacher["teacher"][k] for k in keys])
    for repeats in scores.values():
        for repeat in repeats:
            np.testing.assert_allclose(
                [t["ref_m"] for t in repeat],
                [t["ref_m"] for t in scores["teacher"][0]],
                atol=1.0e-4,
            )
    aggregate_rows = {}
    for name, repeats in scores.items():
        stats = aggregate([r for group in repeats for r in group])
        stats["seed_sr"] = [aggregate(r)["sr"] for r in repeats]
        offline_rows = [row for row in runs if row["name"] == name]
        if offline_rows:
            for key in list(offline_rows[0]):
                if key not in stats and key not in {"name", "sha256", "epoch", "seed"}:
                    stats[key] = float(np.mean([r[key] for r in offline_rows]))
        stats["target_modes"] = {
            target: aggregate(
                [
                    item
                    for group in repeats
                    for key, item in zip(keys, group, strict=True)
                    if targets[key] == target
                ]
            )
            for target in sorted(set(targets.values()))
        }
        aggregate_rows[name] = stats
    comparisons = scene_intervals(scores, [k[0] for k in keys])
    result = {"runs": runs, "models": aggregate_rows, "paired": comparisons}
    out.mkdir(parents=True, exist_ok=True)
    (out / "full.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    with (out / "full.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(runs[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(runs)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "root", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.source, args.root, args.output)
    for label, row in result["models"].items():
        print(label, row["successes"], row["episodes"], round(row["sr"], 4), round(row["spl"], 4))
