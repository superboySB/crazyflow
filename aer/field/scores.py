"""Audit complete paired 3DGS runs and report flight-weighted room bootstrap intervals.

Each draw samples as many rooms as the panel contains, with replacement. Every
task and training seed in a sampled room stays together for both policies.
Intervals are conditional on the trained seeds and this choice of starts.
Target subgroups are descriptive. Geodesic distance is to the annotated point,
whereas object success uses the semantic footprint and a confirmed policy STOP.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from aer.field.flights import SETTINGS, UPSTREAM, _binding, identify

RATES = ("success_rate", "collision_rate", "spl")
DELTAS = ("success_pp", "collision_pp", "spl")
FEATURES = (
    *RATES,
    "false_stop_rate",
    "timeout_rate",
    "path_m",
    "final_distance_m",
    "elapsed_s",
    "wall_s",
)


def _validate(row: dict, name: str, key: str, panel: dict, binding: dict) -> tuple:
    """Check the model, case, timeline, semantic success and SPL before aggregation."""
    from scripts.evaluate_full import check_row

    task = panel["tasks"][key]
    check_row(row, (task["scene_id"], task["episode_id"], name), panel)
    m = row["metrics"]
    measures = ("instruction", "source_episode", "target_mode", "target_label")
    success = row["termination"] == "model_stop" and m["semantic"]["contract_success"]
    distance = m["reference_distance_m"]
    if (
        row["case_id"] != key
        or row["binding"] != binding
        or row["cases_sha256"] != panel["cases"]
        or any(row[k] != task[k] for k in measures)
        or len(row["rgb_sha256"]) != row["steps"] + 1
        or not row["stabilized_virtual_camera"]
        or m["success"] != success
        or distance <= 0
        or row["path_length_m"] < 0
        or not np.isclose(m["spl"], float(success) * distance / max(distance, row["path_length_m"]))
        or any(("tof_min_m" in c) == binding["direct"] for c in row["commands"])
    ):
        raise ValueError(f"Invalid flight {key} {name}")
    return row["seed"], row["poses"][0], row["floor_y_m"], distance


def _features(row: dict) -> list[float]:
    stop, m = row["termination"], row["metrics"]
    return [
        m["success"],
        stop == "collision",
        m["spl"],
        stop == "model_stop" and not m["success"],
        stop == "max_steps",
        row["path_length_m"],
        m["final_distance_m"],
        row["elapsed_s"],
        row["wall_s"],
    ]


def _stats(x: np.ndarray) -> dict:
    return dict(
        n=len(x),
        successes=int(x[:, 0].sum()),
        collisions=int(x[:, 1].sum()),
        false_stops=int(x[:, 3].sum()),
        timeouts=int(x[:, 4].sum()),
        **dict(zip(FEATURES, x.mean(0).tolist(), strict=True)),
    )


def _difference(x: np.ndarray, y: np.ndarray) -> dict:
    d = x[:, :3] - y[:, :3]
    return dict(
        n=len(d),
        first_only=int((d[:, 0] > 0).sum()),
        second_only=int((d[:, 0] < 0).sum()),
        both=int((x[:, 0] * y[:, 0]).sum()),
        **dict(zip(DELTAS, (d.mean(0) * [100, 100, 1]).tolist(), strict=True)),
    )


def _intervals(x: np.ndarray, rooms: np.ndarray, draws: int, paired: bool) -> dict:
    """Keep room multiplicities in the denominator when room sizes differ."""
    distinct, index, counts = np.unique(rooms, return_inverse=True, return_counts=True)
    if len(distinct) < 2:
        return {}
    totals = np.zeros((len(distinct), 3))
    np.add.at(totals, index, x[:, :3])
    n = len(distinct)
    weights = np.random.default_rng(231).multinomial(n, np.full(n, 1 / n), size=draws)
    samples = (weights @ totals) / (weights @ counts)[:, None]
    if paired:
        samples *= [100, 100, 1]
    limits = np.quantile(samples, [0.025, 0.975], axis=0).T.tolist()
    return dict(zip(DELTAS if paired else RATES, limits, strict=True))


def _groups(
    tasks: dict, seeds: list[int], draws: int, x: np.ndarray, y: np.ndarray | None = None
) -> dict:
    """Summarize one policy or a pair, indexed by training seed then case."""
    metadata = list(tasks.values()) * len(seeds)
    fields = {
        "seed": np.repeat(seeds, len(tasks)),
        **{
            field: np.array([r[field] for r in metadata])
            for field in ("scene_id", "target_mode", "target_label")
        },
    }

    def stats(i: np.ndarray) -> dict:
        return _stats(x[i]) if y is None else _difference(x[i], y[i])

    if len(x) != len(metadata) or (y is not None and x.shape != y.shape):
        raise ValueError("Missing paired rows")
    report = {"overall": stats(np.arange(len(x)))}
    for field, values in fields.items():
        label = "scene" if field == "scene_id" else field
        report["by_" + label] = {str(v): stats(values == v) for v in np.unique(values)}
    report["ci95"] = _intervals(x if y is None else x - y, fields["scene_id"], draws, y is not None)
    return report


def summarize(
    root: Path, draws: int = 20000, difficulty: Path | None = None, calibration: Path | None = None
) -> dict:
    """Read all configurations and require each policy to cover the same locked panel."""
    panel = json.loads((root / "panel.json").read_bytes())
    tasks = panel["tasks"]
    settings = SETTINGS.copy()
    if calibration:
        audit = json.loads(calibration.read_bytes())
        if (
            panel.get("calibration_sha256") != hashlib.sha256(calibration.read_bytes()).hexdigest()
            or audit["split"] != "val"
            or not 0 < audit["threshold"] < 1
        ):
            raise ValueError("Invalid validation calibration")
        settings["stop_threshold"] = audit["threshold"]
    elif "calibration_sha256" in panel:
        raise ValueError("Provide the calibration used for this flight")
    if (
        panel["upstream"] != UPSTREAM
        or any(panel[k] != v for k, v in settings.items())
        or not tasks
        or draws < 1
    ):
        raise ValueError("Invalid run protocol")
    if difficulty is not None:
        geometry = json.loads(difficulty.read_bytes())
        chosen = {k for k, v in geometry["lower_bound_m"].items() if v > 0.001}
        if (
            geometry["cases"] != panel["cases"]
            or chosen != set(geometry["strict"])
            or set(tasks) != set(geometry["lower_bound_m"])
            or not chosen
        ):
            raise ValueError("Invalid geometry audit")
        tasks = {k: t for k, t in tasks.items() if k in chosen}
    bindings, groups = {}, {}
    for cfg in sorted(root.glob("config-*.json")):
        data = json.loads(cfg.read_bytes())
        name = data["policy"]
        family, seed = identify(name)
        info = data["binding"]
        if cfg.stem != "config-" + name or info != _binding(name, info, info["direct"]):
            raise ValueError(f"Unexpected config {cfg}")
        if calibration and (
            not info["direct"] or audit["sha256"][name] != info["checkpoint_sha256"]
        ):
            raise ValueError("Wrong calibration weights")
        bindings[name] = info
        groups.setdefault(family, []).append(seed)
    if not groups:
        raise ValueError("No policy configurations")
    for seeds in groups.values():
        seeds.sort()
    # Compare like sensors, feature encoders, text and controllers within each ablation.
    fields = (
        "tof_sha256",
        "text_sha256",
        "mirror_sha256",
        "tracker",
        "fusion",
        "controller",
        "dual",
        "compass",
        "centered",
        "braking_band",
    )
    for a, b in (("jepa", "bc"), ("tinyj", "tinyb")):
        if a in groups and b in groups and groups[a] != groups[b]:
            raise ValueError(f"Unmatched training seeds in {a} and {b}")
        subset = [v for k, v in bindings.items() if identify(k)[0] in (a, b)]
        for f in fields:
            if len({v.get(f) for v in subset}) > 1:
                raise ValueError(f"Different {f} across {a} and {b}")
    starts, frames, features, policies, comparisons = {}, {}, {}, {}, {}
    for family, seeds in groups.items():
        data = []
        for seed in seeds:
            name = family + str(seed)
            for key in tasks:
                path = root / f"{key}__{name}.json"
                row = json.loads(path.read_bytes())
                start = _validate(row, name, key, panel, bindings[name])
                if starts.setdefault(key, start) != start:
                    raise ValueError(f"Unpaired resets or reference distances for {key}")
                frames.setdefault(key, set()).add(row["rgb_sha256"][0])
                data.append(_features(row))
        values = np.asarray(data, dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Non-finite observation")
        features[family] = values
        policies[family] = _groups(tasks, seeds, draws, values)
    for a, b in (("jepa", "bc"), ("tinyj", "tinyb")):
        if a in groups and b in groups:
            comparisons[f"{a}-{b}"] = _groups(tasks, groups[a], draws, features[a], features[b])
    return {
        "cases": panel["cases"],
        "upstream": UPSTREAM,
        "tasks": len(tasks),
        "strict": difficulty is not None,
        "stop_threshold": settings["stop_threshold"],
        "rooms": len({t["scene_id"] for t in tasks.values()}),
        "initial_rgb_mismatches": [key for key, hashes in frames.items() if len(hashes) > 1],
        "bootstrap": {
            "cluster": "scene_id",
            "seed": 231,
            "draws": draws,
            "level": 0.95,
            "weight": "flight",
        },
        "bindings": bindings,
        "policies": policies,
        "comparisons": comparisons,
    }


def main() -> None:
    """Write the complete report and print compact overall estimates."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--draws", type=int, default=20000)
    parser.add_argument("--strict", type=Path, help="Limit to the strict set in difficulty.json")
    parser.add_argument("--calibration", type=Path, help="Verify selected Tiny STOP threshold")
    args = parser.parse_args()
    report = summarize(args.root, args.draws, args.strict, args.calibration)
    out = args.out or args.root / "summary.json"
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        "Tasks",
        report["tasks"],
        "rooms",
        report["rooms"],
        "mismatched first RGBs",
        len(report["initial_rgb_mismatches"]),
    )
    for section in ("policies", "comparisons"):
        for name, result in report[section].items():
            print(name, result["overall"], "95% CI", result["ci95"])


if __name__ == "__main__":
    main()
