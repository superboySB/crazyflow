"""Verify the waypoint transition ablations and bootstrap paired changes over whole scenes."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from scale_nav.data import load_benchmark
from scale_nav.teacher import episode_seed
from scripts.summarize_waypoint import (
    MODES,
    SEEDS,
    lines,
    load,
    load_trials,
    paired,
    selected,
    stats,
)

UPPER = {
    "baseline": "endpoint_jepa",
    "legacy": "endpoint_jepa",
    "original": "transition_jepa",
    "transition": "transition_jepa",
    "control": "transition_supervised",
    "residual": "transition_residual",
    "tracked": "transition_jepa",
    "matched": "transition_supervised",
    "combined": "transition_residual",
}
PAIRS = (
    ("transition", "baseline"),
    ("legacy", "baseline"),
    ("original", "baseline"),
    ("transition", "legacy"),
    ("transition", "original"),
    ("transition", "control"),
    ("control", "legacy"),
    ("control", "baseline"),
    ("residual", "transition"),
    ("residual", "control"),
    ("residual", "legacy"),
    ("residual", "baseline"),
    ("tracked", "transition"),
    ("matched", "control"),
    ("combined", "residual"),
    ("tracked", "matched"),
    ("combined", "matched"),
    ("combined", "tracked"),
    ("tracked", "legacy"),
    ("combined", "legacy"),
    ("tracked", "baseline"),
    ("combined", "baseline"),
)


def check_loss(kind, t):
    total = 4 * t["waypoint"] + t["stop"]
    if kind == "endpoint_jepa":
        total += t["start"] + 0.3 * t["forward"] + 0.25 * t["endpoint"] + t["reg"]
    elif kind in ("transition_jepa", "transition_residual"):
        if kind == "transition_residual":
            total += 2 * t["consistency"]
        total += (
            t["forward"]
            + t["reg"]
            + t["local"]
            + 0.6 * t["goal"]
            + 0.4 * t["reverse"]
            + t["tangent"]
            + t["coupling"]
        )
    elif kind != "transition_supervised":
        raise ValueError(kind)
    if not np.isfinite(list(t.values())).all() or not np.isclose(
        t["loss"], total, rtol=1e-5, atol=1e-5
    ):
        raise ValueError(f"Inconsistent {kind} training loss")


def training(root, waypoint, full):
    choices, traces = {}, {}
    for folder, kind in [
        (waypoint, "endpoint_jepa"),
        (root / "transition", "transition_jepa"),
        (root / "control", "transition_supervised"),
        (root / "residual", "transition_residual"),
    ]:
        choices[kind], traces[kind] = [], []
        for seed in SEEDS:
            choice = selected(folder, full, seed, kind)
            trial = folder / f"wp-{seed}"
            cfg = load(trial / "config.json")
            if kind in ("transition_supervised", "transition_residual"):
                base = load(root / "transition" / trial.name / "config.json")
                if cfg != {**base, "kind": kind}:
                    raise ValueError("Unmatched transition control")
            if kind != "endpoint_jepa" and (
                cfg["horizon"] != 5 or len(cfg["diverse_sha256"]) != 64
            ):
                raise ValueError("Unexpected transition inputs")
            epochs = list(lines(trial / "metrics.jsonl"))
            for i, e in enumerate(epochs, 1):
                if (e["seed"], e["epoch"], e["step"]) != (seed, i, i * 708):
                    raise ValueError("Mismatched training sequence")
                check_loss(kind, e["train"])
                v = e["val"]
                np.testing.assert_allclose(
                    v["selection"],
                    0.5 * v["mean_error_m"] + 0.3 * v["start_error_m"] + 0.2 * v["near_error_m"],
                    atol=1e-5,
                )
            choices[kind].append(choice)
            traces[kind].append({"config": cfg, "losses": [e["train"] for e in epochs]})
    return choices, traces


def compare(a, b, keys, weights, index):
    result = paired(a, b, keys, weights, index)

    def values(x):
        reason = x["termination"]
        return np.array(
            [x["reached"], int(reason == "model_stop" and not x["sr"]), int(reason == "max_steps")]
        )

    diffs = np.mean(
        [[values(x[k]) - values(y[k]) for k in keys] for x, y in zip(a, b, strict=True)], axis=0
    )
    for metric, d in zip(("reach_rate", "false_stop_rate", "timeout_rate"), diffs.T, strict=True):
        samples = (weights @ np.bincount(index, weights=d)) / (weights @ np.bincount(index))
        result[metric] = {
            "delta": float(d.mean()),
            "ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
        }
    return result


def metrics(items):
    out = stats(items)
    out.update(
        reach_rate=out["reached"] / len(items),
        missed_stops=out["reached"] - out["successes"],
        false_stop_rate=out["false_stops"] / len(items),
        timeout_rate=out["timeout"] / len(items),
    )
    return out


def check_pairing(trials, hashes, keys):
    if (
        hashes["baseline"] != hashes["original"]
        or any(
            hashes[name] != hashes["transition"]
            for name in UPPER
            if name not in ("baseline", "original")
        )
        or hashes["baseline"] == hashes["legacy"]
    ):
        raise ValueError("Inconsistent ToF checkpoint pairing")
    for seed in SEEDS:
        for group in UPPER:
            rows = trials[group][seed]
            ref = trials["baseline"][0]
            np.testing.assert_allclose(
                [rows[k]["ref_m"] for k in keys], [ref[k]["ref_m"] for k in keys], atol=1e-4
            )
            if any("reached" not in r for r in rows.values()):
                raise ValueError("Incomplete decision-only STOP audit")
        for x, y in [
            ("baseline", "legacy"),
            ("original", "transition"),
            ("tracked", "transition"),
            ("matched", "control"),
            ("combined", "residual"),
        ]:
            np.testing.assert_allclose(
                [trials[x][seed][k]["initial"] for k in keys],
                [trials[y][seed][k]["initial"] for k in keys],
                atol=1e-5,
            )


def check_inputs(root, choices):
    # Required for reporting. Old baseline metadata predates these service fields.
    text_hashes = set()
    for name, kind in UPPER.items():
        if name == "baseline":
            continue
        services = load(root / name / "eval" / "summary.json")["protocol"]["waypoint_services"]
        for meta in services.values():
            if (
                meta["upper"] != kind
                or meta["reactive"] != (name != "legacy")
                or meta.get("carry_waypoint", False) != (name in {"tracked", "matched", "combined"})
            ):
                raise ValueError(f"Wrong upper or local tracker for {name}")
            if name != "legacy":
                text_hashes.add(meta["text_sha256"])
    if len(text_hashes) != 1 or len(next(iter(text_hashes))) != 64:
        raise ValueError("Unmatched transition instruction caches")
    probes = {}
    for name in ("transition", "residual"):
        rows = load(root / name / "probe.json")["seeds"]
        if len(rows) != 3:
            raise ValueError("Expected three probes")
        for seed, row in enumerate(rows):
            if (
                row["pairs"] != 5474
                or row["seed"] != seed
                or row["sha256"] != choices[UPPER[name]][seed]["sha256"]
            ):
                raise ValueError("Mismatched single-step probe")
        probes[name] = rows
    return {"benchmark_text_sha256": text_hashes.pop(), "single_step": probes}


def summarize(source, root, waypoint, full, output):
    expected = {
        (e["scene_id"], e["episode_id"]): e["instruction"]
        for e in load_benchmark(source)["episodes"]
    }
    keys = sorted(expected)
    scenes, index = np.unique([k[0] for k in keys], return_inverse=True)
    if len(scenes) != 45 or len(keys) != 157:
        raise ValueError("Wrong benchmark coverage")
    choices, traces = training(root, waypoint, full)
    trials, hashes = {}, {}
    for name, kind in UPPER.items():
        folder = waypoint if name == "baseline" else root / name
        scores, hashes[name] = load_trials(
            folder, expected, choices[kind], MODES if name == "baseline" else ("wp-net",)
        )
        trials[name] = [scores[f"wp-net-{i}"] for i in SEEDS]
        for r in lines(folder / "eval" / "episode_results.jsonl"):
            if r["policy"].startswith("wp-net-") and (
                r["mode"] != "state_dynamics" or r["seed"] != episode_seed(r["scene"], r["episode"])
            ):
                raise ValueError("Unexpected rollout mode or episode seed")
    check_pairing(trials, hashes, keys)
    runs, models = [], {}
    for name, kind in UPPER.items():
        repeats = trials[name]
        models[name] = metrics([r for group in repeats for r in group.values()])
        for seed, group in enumerate(repeats):
            pick = choices[kind][seed]
            losses = traces[kind][seed]["losses"]
            runs.append(
                {
                    "name": name,
                    "seed": seed,
                    "kind": kind,
                    "epoch": pick["epoch"],
                    "checkpoint_sha256": pick["sha256"],
                    "tof_sha256": hashes[name],
                    "selected_train_loss": losses[pick["epoch"] - 1]["loss"],
                    "final_train_loss": losses[-1]["loss"],
                    "val_selection_m": pick["val"]["selection"],
                    **metrics(list(group.values())),
                }
            )
    weights = np.random.default_rng(231).multinomial(
        len(scenes), np.full(len(scenes), 1 / len(scenes)), size=10000
    )
    pairs = {
        f"{x} minus {y}": compare(trials[x], trials[y], keys, weights, index) for x, y in PAIRS
    }
    result = {
        **check_inputs(root, choices),
        "models": models,
        "runs": runs,
        "pairs": pairs,
        "selected": choices,
        "training": traces,
        "tof_sha256": hashes,
        "bootstrap": {"unit": "scene", "scenes": 45, "tasks": 157, "resamples": 10000, "seed": 231},
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "transition.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    with (output / "transition.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(runs[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(runs)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path)
    for key, path in [
        ("root", "runs/vla"),
        ("waypoint", "runs/waypoint"),
        ("full", "runs/full"),
        ("output", "reports"),
    ]:
        p.add_argument("--" + key, type=Path, default=Path(path))
    print(json.dumps(summarize(**vars(p.parse_args()))["models"], indent=2))
