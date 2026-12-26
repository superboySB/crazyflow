"""Release integrity, actual deployed frame and reproducible flight-level tables."""

import json
from pathlib import Path

import jax
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from crazyflow import physics
from rgb_yopo import analyze, evaluate, export, infer, model, suite, world

ROOT = suite.ROOT


def test_release_summary_and_camera_records(tmp_path):
    rows = analyze.read([ROOT / "episodes.csv"])
    assert len(rows) == len(suite.CASES) * len(world.SCENES) * 32
    summary, paired = analyze.summary(rows)
    for name, items in (("summary", summary), ("paired", paired)):
        filename = name + ".csv"
        analyze.write(tmp_path / filename, items)
        assert (tmp_path / filename).read_bytes() == (ROOT / filename).read_bytes()
    page = Path("reports/rgb-yopo.html").read_text()
    flights = json.loads(page.split("const flights=", 1)[1].split(";\n", 1)[0])
    assert len(flights) == 2 * len(world.SCENES)
    for f in flights:
        tag = "full" if f["camera"] == "ray" else "splat"
        (r,) = [
            r
            for r in rows
            if r["tag"] == tag and r["scene"] == f["scene"] and int(r["seed"]) == f["seed"]
        ]
        assert f["result"] == r["result"]
        np.testing.assert_allclose(f["time"][-1], float(r["seconds"]))
        np.testing.assert_allclose(
            min(t[-1] for t in f["trace"]), float(r["clearance_m"]), atol=1e-6
        )


def test_frozen_checkpoints_and_protocols():
    for tag, (file, mode, camera, speed) in suite.CASES.items():
        config = json.loads((ROOT / "protocol" / f"{tag}.json").read_text())
        assert (mode, camera, speed) == (config["mode"], config["camera"], config["speed"])
        assert config["sha256"][str(ROOT / file)] == evaluate.digest(ROOT / file)
        assert evaluate.digest(physics.PARAM_FILE) in config["sha256"].values()
        assert config["seed"] == 7300 and config["episodes"] == 32
    run = ROOT / "model"
    expert = model.load(run / "expert.npz", ("plan", "depth"))
    branch = model.load(run / "transfer.npz", ("rgb", "auxiliary"))
    distilled = model.load(run / "distilled.npz", ("rgb", "plan"))
    deployed = model.load(run / "policy.npz", ("rgb", "plan"))
    for actual, expected in (
        (distilled["plan"], expert["plan"]),
        (distilled["rgb"], branch["rgb"]),
        (deployed["rgb"], branch["rgb"]),
    ):
        for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
            np.testing.assert_array_equal(a, b)
    assert any(
        not np.array_equal(a, b)
        for a, b in zip(
            jax.tree.leaves(deployed["plan"]), jax.tree.leaves(distilled["plan"]), strict=True
        )
    )
    assert sum(x.size for x in jax.tree.leaves(deployed)) == 169094


def test_published_tensorboard_matches_training_logs():
    for name in ("model", "baseline", "single", "temporal", "robust", "material"):
        run = ROOT / name
        records = [json.loads(line) for line in (run / "training.jsonl").read_text().splitlines()]
        a, b, _ = json.loads((run / "config.json").read_text())["steps"]
        offsets = {"expert": 0, "transfer": a, "adapt": a + b, "baseline": 0}
        events = EventAccumulator(str(run / "tensorboard")).Reload()
        for stage in {r["stage"] for r in records}:
            rows = [r for r in records if r["stage"] == stage]
            values = events.Scalars(f"train/{stage}/loss")
            assert [v.step for v in values] == [offsets[stage] + r["step"] for r in rows]
            np.testing.assert_allclose(
                [v.value for v in values], [r["loss"] for r in rows], rtol=1e-6
            )


def test_live_frame_split_export(tmp_path):
    params = model.load(infer.DEFAULT)
    sample_path = ROOT / "example.npz"
    sample, speed, choice = export.example(sample_path, 12)
    assert export.export(params, sample, speed, tmp_path) == choice
    for file in ["planner.mlir", "encoder.mlir"]:
        assert "stablehlo" in (tmp_path / file).read_text()
