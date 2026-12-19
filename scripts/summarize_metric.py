"""Audit single-frame JEPA training and matched closed-loop waypoint runs."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from scale_nav.data import load_benchmark
from scale_nav.teacher import episode_seed
from scripts.metric_suite import REPLAY, TRAIN, TRIALS, deployment, folders
from scripts.summarize_transition import compare, metrics
from scripts.summarize_waypoint import SEEDS, lines, load, load_trials

ASSETS = {
    "jepa": "transition",
    "risk-jepa": "transition-risk",
    "risk-bc": "supervised-risk",
    "escape-risk-jepa": "transition-recovery",
    "escape-risk-bc": "supervised-recovery",
}

PAIRS = {
    "legacy": ["old"],
    "legacy-risk": ["old", "legacy"],
    "prior": ["previous"],
    "foundation": ["previous", "old"],
    "centered": ["bc", "foundation", "prior", "legacy", "direct", "center-no-mirror"],
    "center-risk": [
        "centered",
        "center-bc-risk",
        "center-local-bc",
        "bc-pair",
        "foundation",
        "previous",
        "old",
        "legacy-risk",
    ],
    "recovery": [
        "center-risk",
        "recovery-local-bc",
        "recovery-upper-bc",
        "recovery-bc",
        "previous",
        "old",
        "foundation",
        "legacy-risk",
        "centered",
    ],
    "recovery-bc": ["bc-pair"],
    "bc-pair": ["center-bc-risk"],
    "center-local-bc": ["bc-pair"],
    "recovery-local-bc": ["recovery-bc"],
}


def check_epoch(t, supervised):
    if not np.isfinite(list(t.values())).all():
        raise ValueError("Non-finite training trace")
    bc = 4 * t["waypoint"] + t["stop"] + 2 * t["anchor"] + 0.8 * t["bearing"] + 0.4 * t["arrival"]
    dyn = (
        t["forward"]
        + t["reg"]
        + t["local"]
        + 0.6 * t["goal"]
        + 0.4 * t["reverse"]
        + t["tangent"]
        + t["coupling"]
    )
    loss = bc if supervised else bc + 0.35 * dyn + 0.65 * t["consistency"] + 0.25 * t["progress"]
    np.testing.assert_allclose(
        [t["supervised"], t["dynamics"], t["loss"]], [bc, dyn, loss], atol=2e-5
    )


def training(root):
    choices, logs = {}, {}
    for name, argv in TRAIN.items():
        choices[name], logs[name] = [], []
        for i in SEEDS if name in {"centered", "center-bc"} else [0]:
            folder = root / name / f"wp-{i}"
            cfg = load(folder / "config.json")
            choice = load(folder / "selected.json")
            epochs = list(lines(folder / "metrics.jsonl"))
            bc = "--supervised-only" in argv
            target = "metric_bc" if bc else "metric_jepa"
            if bc and cfg != {**logs["centered"][i]["config"], "kind": target}:
                raise ValueError("Unmatched BC control")
            if (
                cfg["kind"] != target
                or cfg["seed"] != i
                or cfg["steps"] != 3776
                or len(epochs) != cfg["epochs"]
                or cfg["epochs"] != 8
                or cfg["batch"] != 192
                or any(
                    cfg.get(k, False) != ("--" + k in argv) for k in ("compass", "dual", "centered")
                )
            ):
                raise ValueError(f"Invalid training configuration in {folder}")
            for j, e in enumerate(epochs, 1):
                if (e["seed"], e["epoch"], e["step"]) != (i, j, j * 472):
                    raise ValueError("Incomplete training trace")
                check_epoch(e["train"], bc)
                v = e["val"]
                np.testing.assert_allclose(
                    v["selection"],
                    0.5 * v["mean_error_m"] + 0.3 * v["start_error_m"] + 0.2 * v["near_error_m"],
                    atol=1e-5,
                )
            best = min(epochs, key=lambda e: e["val"]["selection"])
            v = choice["val"]
            if (
                choice["seed"] != i
                or choice["epoch"] != best["epoch"]
                or len(choice["sha256"]) != 64
                or (v["episodes"], v["frames"], v["pairs"]) != (140, 5614, 5474)
                or not np.isfinite(list(v.values())).all()
            ):
                raise ValueError(f"Invalid validation choice in {folder}")
            np.testing.assert_allclose(v["selection"], best["val"]["selection"], atol=1e-5)
            choices[name].append(choice)
            logs[name].append({"config": cfg, "loss": [e["train"]["loss"] for e in epochs]})
    return choices, logs


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def replay(runs, expected, choices, trials, hashes, weights, index):
    root = runs / "dec20"
    keys = sorted(expected)
    rows, groups = {}, {}
    for trial, (parent, _) in REPLAY.items():
        top, bottom, ids = deployment(root, trial)
        model, controller, _, _ = TRIALS[parent]
        picks = [load(top / f"wp-{i}" / "selected.json") for i in SEEDS]
        checksums = []
        for pick, choice in zip(picks, choices[model], strict=True):
            path = top / f"wp-{pick['seed']}" / "best.pt"
            if (
                pick["training_sha256"] != choice["sha256"]
                or pick["epoch"] != choice["epoch"]
                or (path.exists() and digest(path) != pick["sha256"])
            ):
                raise ValueError("Release weights differ from selected checkpoint")
            checksums.append(pick["sha256"])
        picks.append(
            {"epoch": 0, "sha256": hashlib.sha256("".join(checksums).encode()).hexdigest()}
        )
        folder = root / trial
        scores, sha = load_trials(folder, expected, picks, ("wp-net",), ids)
        if sha != hashes[controller] or sha != digest(bottom):
            raise ValueError("Release controller mismatch")
        protocol = load(folder / "eval/summary.json")["protocol"]
        if bool(protocol.get("sensor_noise")) != trial.startswith("noise"):
            raise ValueError("Unexpected perturbation")
        for item in lines(folder / "eval/episode_results.jsonl"):
            if item["mode"] != "state_dynamics" or item["seed"] != episode_seed(
                item["scene"], item["episode"]
            ):
                raise ValueError("Unexpected release flight protocol")
        rows[trial] = {}
        for i in ids:
            tag = f"wp-net-{i}"
            meta = protocol["waypoint_services"][tag]
            if meta["shuffle"] != (trial == "shuffle") or (
                i == 3 and meta["member_sha256"] != checksums
            ):
                raise ValueError("Incorrect shuffle or ensemble")
            if any(
                not meta[key]
                for key in ("centered", "mirror_sha256", "compass", "dual", "carry_waypoint")
            ):
                raise ValueError("Missing input of released policy")
            group = scores[tag]
            # A deployment replay is a reproducibility check, never an extra seed.
            if i != 3 and trial != "shuffle" and not trial.startswith("noise"):
                ref = trials[parent][i]
                for k in keys:
                    for field in ("sr", "termination", "reached", "steps"):
                        if group[k][field] != ref[k][field]:
                            raise ValueError(f"Changed release outcome: {trial} {k} {field}")
                    np.testing.assert_allclose(group[k]["initial"], ref[k]["initial"], atol=1e-5)
                    np.testing.assert_allclose(group[k]["spl"], ref[k]["spl"], atol=1e-5)
            key = "ensemble" if i == 3 else "single"
            rows[trial][key] = {"service": meta, **metrics(list(group.values()))}
            groups[trial, key] = group
    pairs = {}
    for a, b in (
        ("noise", "release"),
        ("noise-bc", "release-bc"),
        ("noise-local", "release-local-risk"),
        ("noise", "noise-bc"),
        ("release", "release-bc"),
        ("release", "shuffle"),
        ("release", "release-cross"),
        ("release", "release-upper-bc"),
        ("release-risk", "release-local-risk"),
        ("release-local-risk", "release-bc-risk"),
        ("release-risk", "release-bc-risk"),
    ):
        if (a, "ensemble") in groups and (b, "ensemble") in groups:
            pairs[f"{a} minus {b}"] = compare(
                [groups[a, "ensemble"]], [groups[b, "ensemble"]], keys, weights, index
            )
    for trial in rows:
        if (trial, "single") in groups:
            pairs[f"{trial} ensemble minus single"] = compare(
                [groups[trial, "ensemble"]], [groups[trial, "single"]], keys, weights, index
            )
    return {"rows": rows, "pairs": pairs}


def outcomes(trials, keys):
    def outcome(r):
        if r["sr"]:
            return "S"
        return {"model_stop": "F", "collision": "C", "max_steps": "T"}[r["termination"]]

    return {
        "scene_sizes": np.unique([k[0] for k in keys], return_counts=True)[1].tolist(),
        "by_seed": {
            name: ["".join(outcome(g[k]) for k in keys) for g in repeats]
            for name, repeats in trials.items()
        },
    }


def summarize(source, runs, output):
    expected = {
        (e["scene_id"], e["episode_id"]): e["instruction"]
        for e in load_benchmark(source)["episodes"]
    }
    keys = sorted(expected)
    scenes, index = np.unique([k[0] for k in keys], return_inverse=True)
    if len(scenes) != 45 or len(keys) != 157:
        raise ValueError("Wrong benchmark coverage")
    choices, logs = training(runs / "dec20/upper")
    trials, hashes, models, rows = {}, {}, {}, []
    text, initial = {}, {}
    for name, (model, ctrl, mirror, carry) in TRIALS.items():
        top, bottom, folder = folders(runs, name)
        if model not in choices:
            choices[model] = [load(top / f"wp-{i}" / "selected.json") for i in SEEDS]
        scores, sha = load_trials(folder, expected, choices[model], ("wp-net",))
        if ctrl in ASSETS:
            asset = Path(__file__).resolve().parents[1] / "assets/tof" / (ASSETS[ctrl] + ".pt")
            if digest(asset) != sha:
                raise ValueError("Released controller differs from rollout")
        if hashes.setdefault(ctrl, sha) != sha or (bottom.exists() and digest(bottom) != sha):
            raise ValueError("Mixed controller versions")
        for r in lines(folder / "eval/episode_results.jsonl"):
            if r["mode"] != "state_dynamics" or r["seed"] != episode_seed(r["scene"], r["episode"]):
                raise ValueError("Different simulator or random seed")
        services = load(folder / "eval/summary.json")["protocol"]["waypoint_services"]
        trials[name] = []
        for seed in SEEDS:
            tag = f"wp-net-{seed}"
            meta = services[tag]
            items = scores[tag]
            choice = choices[model][seed]
            if (
                meta["reactive"] != (model != "waypoint")
                or meta.get("carry_waypoint", False) != carry
            ):
                raise ValueError(f"Wrong tracker for {name}")
            if model in TRAIN and (
                meta["upper"] != logs[model][seed]["config"]["kind"]
                or not all(meta[k] for k in ("centered", "dual", "compass"))
                or meta["controller"] != ("foundation" if ctrl == "foundation" else "transition")
                or bool(meta["mirror_sha256"]) != mirror
            ):
                raise ValueError(f"Wrong runtime configuration for {name}")
            for k in ["text_sha256"] + (["mirror_sha256"] if mirror else []):
                field = "legacy_text" if model == "waypoint" else k
                if len(meta[k]) != 64 or text.setdefault(field, meta[k]) != meta[k]:
                    raise ValueError("Mismatched text embeddings")
            points = np.array([items[k]["initial"] for k in keys])
            np.testing.assert_allclose(
                points, initial.setdefault((model, mirror, seed), points), atol=1e-5
            )
            distances = [items[k]["ref_m"] for k in keys]
            np.testing.assert_allclose(
                distances, initial.setdefault("reference", distances), atol=1e-4
            )
            if any("reached" not in r for r in items.values()):
                raise ValueError("Incomplete STOP audit")
            trials[name].append(items)
            rows.append(
                {
                    "name": name,
                    "seed": seed,
                    "upper": model,
                    "controller": ctrl,
                    "epoch": choice["epoch"],
                    "checkpoint_sha256": choice["sha256"],
                    "tof_sha256": sha,
                    **metrics(list(items.values())),
                }
            )
        models[name] = metrics([r for x in trials[name] for r in x.values()])
    weights = np.random.default_rng(231).multinomial(
        len(scenes), np.full(len(scenes), 1 / len(scenes)), size=10000
    )
    pairs = {
        f"{a} minus {b}": compare(trials[a], trials[b], keys, weights, index)
        for a, refs in PAIRS.items()
        for b in refs
    }
    result = {
        "deployment": replay(runs, expected, choices, trials, hashes, weights, index),
        "outcomes": outcomes(trials, keys),
        "models": models,
        "runs": rows,
        "pairs": pairs,
        "selected": choices,
        "training": logs,
        "trials": TRIALS,
        "tof_sha256": hashes,
        "text": text,
        "bootstrap": {"unit": "scene", "scenes": 45, "tasks": 157, "resamples": 10000, "seed": 231},
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "metric.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    with (output / "metric.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("reports"))
    print(json.dumps(summarize(**vars(parser.parse_args()))["models"], indent=2))
