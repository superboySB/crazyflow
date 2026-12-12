"""Verify the RGB training archive, TensorBoard curves and paired flight results."""

import argparse
import hashlib
import json
from collections import defaultdict
from graphlib import TopologicalSorter
from itertools import product
from pathlib import Path

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

DOCS = Path("docs/rgb2")
WEIGHTS = Path("assets/rgb2")
POLICIES = Path("assets/policies")
SUITES = {
    "standard": (0.11, 1.0),
    "narrow": (0.08, 1.0),
    "gust": (0.11, 1.5),
    "combined": (0.08, 1.5),
}
MEANS = {
    "short_mae_mm": "short_mm",
    "wide_mae_mm": "wide_mm",
    "tilt_mae_deg": "tilt_error_deg",
    "vx_mps": "speed",
}
CAMERAS = ("analytic", "mujoco")


def _sha(path: Path, kind: str = "rgb") -> str:
    with np.load(path, allow_pickle=False) as model:
        assert model["kind"] == kind and len(model.files) > 1, path
        assert all(np.isfinite(model[k]).all() for k in model.files if k != "kind"), path
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _training(training: dict) -> dict:
    assert training and set(training) == {p.stem for p in WEIGHTS.glob("*.npz")}
    hashes = {name: _sha(WEIGHTS / f"{name}.npz") for name in training}
    hashes["rgb"] = _sha(POLICIES / "rgb.npz")
    parents = {}
    for name, run in training.items():
        cfg, curve = run["config"], run["curve"]
        assert run["sha256"] == hashes[name], name
        assert cfg["obs"] == "rgb" and cfg["validation_seed"] == 40003, name
        np.testing.assert_allclose(cfg["box_half_m"], [0.07, 0.07, 0.02])
        assert Path(cfg["output"]).name == name
        if cfg["method"] == "dagger":
            teacher = Path(cfg["teacher"])
            assert teacher.parent == POLICIES and not cfg.get("init"), name
            assert cfg["teacher_sha256"] == _sha(teacher, "state"), name
        else:
            assert cfg["method"] == "bptt", name
            source = Path(cfg["init"])
            if source.parent in (POLICIES, WEIGHTS):
                parent = source.stem
                assert source == (POLICIES if parent == "rgb" else WEIGHTS) / f"{parent}.npz"
            else:
                parent = source.parent.name
                upstream = training[parent]
                assert source.name in {"best.npz", "last.npz"}
                assert source.parent == Path(upstream["config"]["output"])
                if source.stem != upstream["selection"]:
                    # Both files coincide when the final validation set a new record.
                    points = upstream["curve"]
                    assert max(points, key=lambda p: p["score"]) == points[-1], name
            assert cfg["init_hash"] == hashes[parent], name
            parents[name] = [parent]
        steps = [*range(0, cfg["steps"], cfg["interval"]), cfg["steps"]]
        assert [p["step"] for p in curve] == steps, name
        for p in curve:
            assert p["samples"] == p["step"] * cfg["batch"] * 32, name
            rates = [p[key] for key in ("success", "narrow", "gust", "combined")]
            assert all(0 <= r <= 1 for r in (*rates, p["steep"], p["collision"])), name
            np.testing.assert_allclose(p["score"], np.average(rates, weights=[2, 1, 1, 1]))
        assert run["selection"] in {"best", "last"}, name
        selected = max(curve, key=lambda p: p["score"]) if run["selection"] == "best" else curve[-1]
        assert selected["step"] == run["step"], name
    TopologicalSorter(parents).prepare()
    return hashes


def _events(name: str, run: dict, rows: list) -> None:
    expected = defaultdict(list)
    for point in run["curve"]:
        step = point["step"]
        for key, value in point.items():
            if key in ("step", "update"):
                continue
            group = "progress" if key in ("seconds", "samples") else "validation"
            expected[f"{group}/{key}"].append((step, value))
        keys = run["config"]["update_names"] if step else []
        for label, value in zip(keys, point["update"], strict=True):
            expected[f"train/{label}"].append((step, value))
    for row in rows:
        if row["name"] == name:
            for key in ("success_rate", "margin_p05_mm", *MEANS):
                if row[key] is not None:
                    expected[f"test/{row['suite']}/{key}"].append((run["step"], row[key]))
    events = EventAccumulator(str(DOCS / "tensorboard" / name), size_guidance={"scalars": 0})
    events.Reload()
    assert set(events.Tags()["scalars"]) == set(expected), name
    for tag, points in expected.items():
        actual = events.Scalars(tag)
        assert [e.step for e in actual] == [s for s, _ in points], (name, tag)
        values = np.array([v for _, v in points], dtype=np.float32)
        assert np.isfinite(values).all(), (name, tag)
        np.testing.assert_array_equal([e.value for e in actual], values, err_msg=f"{name}/{tag}")


def _episodes(path: Path, row: dict) -> np.ndarray:
    with np.load(path, allow_pickle=False) as raw:
        data = dict(raw)
    assert all(v.shape == (row["episodes"],) for v in data.values()), path
    cross = np.isfinite(data["margin"])
    steep = np.abs(data["roll"]) > np.deg2rad(20.0)
    success = data["valid"] & ~data["grounded"] & data["passed"] & ~data["collision"]
    np.testing.assert_array_equal(data["success"], success)
    np.testing.assert_array_equal(data["passed"], (data["exit_x"] > 0.25) & cross)
    np.testing.assert_array_equal(data["collision"], data["margin"] <= 0)
    tick = data["event_tick"]
    np.testing.assert_array_equal(tick > 0, cross)
    assert np.all((tick <= 32 * 6) & (cross | (tick == -1))), path
    np.testing.assert_array_equal(data["event_frame"], np.where(cross, 1 + (tick - 1) // 6, -1))
    counts = dict(
        success=success,
        steep_episodes=steep,
        steep_success=success & steep,
        reached=cross,
        ground=data["grounded"],
        collision=data["collision"],
        nonfinite=~data["valid"],
    )
    for key, indicator in counts.items():
        assert indicator.sum() == row[key], (path, key)
    if cross.any():
        for key, field in MEANS.items():
            np.testing.assert_allclose(data[field][cross].mean(), row[key], err_msg=str(path))
        np.testing.assert_allclose(
            1000 * np.percentile(data["margin"][cross], 5), row["margin_p05_mm"], err_msg=str(path)
        )
    return data["roll"]


def _report(rows: list, hashes: dict, seed: int, directory: Path | None = None) -> None:
    expected = set(product(hashes, (*SUITES, "blind")))
    assert len(rows) == len(expected) and {(r["name"], r["suite"]) for r in rows} == expected
    assert len({r["steep_episodes"] for r in rows}) == 1
    rolls = None
    if directory:
        assert {p.stem for p in directory.glob("*.npz")} == {f"{n}-{s}" for n, s in expected}
    for r in rows:
        name, suite = r["name"], r["suite"]
        assert r["kind"] == "rgb" and r["sha256"] == hashes[name], (name, suite)
        assert (r["seed"], r["episodes"], r["batch"]) == (seed, 8192, 512)
        assert (r["height"], r["domain"]) == SUITES.get(suite, SUITES["standard"])
        assert r["blind"] == (suite == "blind") and r["nonfinite"] == 0
        assert r["success_rate"] == r["success"] / r["episodes"]
        assert 0 <= r["steep_success"] <= min(r["success"], r["steep_episodes"])
        assert r["success"] - r["steep_success"] <= r["episodes"] - r["steep_episodes"]
        assert 0 <= r["collision"] <= r["reached"] - r["success"] <= r["episodes"]
        assert r["reached"] <= r["episodes"] and 0 <= r["ground"] <= r["episodes"] - r["success"]
        for key in ("margin_p05_mm", *MEANS):
            assert np.isfinite(r[key]) if r["reached"] else r[key] is None
        if directory:
            current = _episodes(directory / f"{name}-{suite}.npz", r)
            if rolls is not None:
                np.testing.assert_array_equal(current, rolls)
            rolls = current


def _compare(archive: list, hashes: dict, seed: int, directory: Path | None) -> None:
    _report(archive, hashes, seed)
    if directory:
        rows = json.loads((directory / "summary.json").read_text())
        _report(rows, hashes, seed, directory)
        reference = {(r["name"], r["suite"]): r for r in archive}
        for row in rows:
            key = row["name"], row["suite"]
            old = reference[key]
            changes = []
            for k, v in old.items():
                if row[k] != v:
                    delta = f"{row[k] - v:+.5g}" if None not in (row[k], v) else f"{v} -> {row[k]}"
                    changes.append(f"{k} {delta}")
            if changes:
                print(f"{seed} {key[0]}/{key[1]} vs archive: {', '.join(changes)}")
        print(f"Rechecked {sum(r['episodes'] for r in rows):,} flights for seed {seed}.")


def _camera(hashes: dict) -> None:
    camera = json.loads((DOCS / "camera.json").read_text())
    seeds, n = camera["seeds"], camera["episodes_per_seed"]
    assert n > 0 and seeds and len(seeds) == len(set(seeds))
    expected = set(product(hashes, SUITES, seeds))
    hits = defaultdict(set)
    for run in camera["runs"]:
        name, suite, seed = Path(run["checkpoint"]).stem, run["suite"], run["seed"]
        expected.remove((name, suite, seed))
        assert run["sha256"] == hashes[name] and run["episodes"] == n
        assert (run["height"], run["domain"]) == SUITES[suite]
        a, b = (set(run[k]["successful_indices"]) for k in CAMERAS)
        for key, indices in zip(CAMERAS, (a, b), strict=True):
            data = run[key]
            assert len(indices) == len(data["successful_indices"]) == data["success"]
            assert indices <= set(range(n)) and data["invalid"] == 0
            assert 0 <= data["collision"] <= n - data["success"]
            hits[name, suite, key].update((seed, i) for i in indices)
        assert run["paired"] == dict(
            both=len(a & b),
            analytic_only=len(a - b),
            mujoco_only=len(b - a),
            neither=n - len(a | b),
        )
    assert not expected
    remaining = set(product(hashes, SUITES, CAMERAS))
    total = n * len(seeds)
    for r in camera["summary"]:
        key = Path(r["checkpoint"]).stem, r["suite"], r["camera"]
        remaining.remove(key)
        assert (r["height"], r["domain"]) == SUITES[r["suite"]]
        assert Path(r["baseline"]).stem == "rgb" and r["episodes"] == total and r["invalid"] == 0
        old, new = hits["rgb", r["suite"], r["camera"]], hits[key]
        assert (r["baseline_success"], r["success"]) == (len(old), len(new))
        assert (r["gained"], r["lost"]) == (len(new - old), len(old - new))
        assert r["success_pct"] == 100 * len(new) / total
        assert r["delta_pp"] == 100 * (len(new) - len(old)) / total
    assert not remaining


def _selection(training: dict, hashes: dict, fresh: list) -> None:
    selection = json.loads((DOCS / "selection.json").read_text())
    candidates = selection["candidates"]
    for name, item in candidates.items():
        run = training[name]
        assert item["sha256"] == hashes[name]
        point = next(x for x in run["curve"] if x["step"] == run["step"])
        n, hits = selection["episodes"], item["mujoco_hits"]
        assert set(hits) == set(SUITES) and all(0 <= count <= n for count in hits.values())
        assert item["validation"] == point["score"]
        assert item["camera_score"] == (sum(hits.values()) + hits["standard"]) / (5 * n)
        assert item["score"] == (item["validation"] + item["camera_score"]) / 2
    winner = max(candidates, key=lambda k: candidates[k]["score"])
    assert winner == selection["winner"]
    sensors = json.loads((DOCS / "sensors.json").read_text())
    standard = next(x for x in fresh if x["name"] == winner and x["suite"] == "standard")
    for key in ("sha256", "seed", "episodes", "batch"):
        assert sensors[key] == standard[key]
    cases = {x["case"]: x for x in sensors["results"]}
    assert cases["ideal"]["success"] == standard["success"]
    for row in cases.values():
        assert row["success_rate"] == row["success"] / standard["episodes"]
        assert row["nonfinite"] == 0


def main() -> None:
    """Check the archive alone or compare it with outputs from either evaluation seed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=Path, help="compare directory for seed 714203")
    parser.add_argument("--fresh", type=Path, help="compare directory for seed 851027")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O so that assertions are enabled")
    training = json.loads((DOCS / "training.json").read_text())
    hashes = _training(training)
    report = json.loads((DOCS / "summary.json").read_text())
    fresh = json.loads((DOCS / "fresh.json").read_text())
    pair = {r["name"]: hashes[r["name"]] for r in fresh}
    assert len(pair) == 2 and "rgb" in pair
    _compare(report, hashes, 714203, args.episodes)
    _compare(fresh, pair, 851027, args.fresh)
    for name, run in training.items():
        _events(name, run, report)
    _camera(pair)
    _selection(training, hashes, fresh)
    print(
        f"Verified {len(training)} RGB policies and TensorBoard runs, "
        f"{len(report) + len(fresh)} test rows and paired camera results."
    )


if __name__ == "__main__":
    main()
