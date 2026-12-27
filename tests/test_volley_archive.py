"""Recompute release metadata from validation traces, TensorBoard and independent games."""

from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from volley import evaluate, plot, train
from volley.storage import read

BASE = Path("release")
RESULTS = BASE / "test"
SEEDS = evaluate.SEEDS


def test_tensorboard_and_selection():
    configs = sorted(BASE.rglob("config.json"))
    assert len(configs) == 52
    for config in configs:
        d = config.parent
        cfg, best = evaluate.verified(d)
        history = read(d / "history.json")
        with np.load(d / "best.npz", allow_pickle=False) as a:
            assert all(np.isfinite(x).all() for x in a.values())
            assert a["b2"].shape == (3 if d.parent == BASE else 4,)
        assert cfg["seconds"] >= history[-1]["seconds"] > 0
        assert np.all(np.diff([r["seconds"] for r in history]) > 0)
        assert cfg["validation_key"] not in (
            evaluate.EVAL_KEY,
            evaluate.CROSS_KEY,
            evaluate.PROBE_KEY,
        )
        tb = EventAccumulator(str(d / "tensorboard"), size_guidance={"scalars": 0}).Reload()
        data = tb.Scalars("validation/score")
        assert [(e.step, e.value) for e in data] == [(r["step"], r["score"]) for r in history]
        assert max(data, key=lambda e: e.value).step == best["step"]
        assert tb.Scalars("train/sigma")[-1].step == cfg["steps"]
        if d.parent == BASE:
            assert cfg["seed"] == 7
            for name in ("vehicle.toml", "controller.toml"):
                assert (d / name).read_bytes() == (Path("config") / name).read_bytes()
        else:
            assert cfg["validation_key"] == train.VALID and len(data) == 17
            assert cfg["validate"] == 512
            assert cfg["drone_steps"] == 10 * cfg["env_frames"]
            assert (
                cfg["env_frames"] == cfg["batch"] * cfg.get("collect", cfg["steps"]) * cfg["frames"]
            )
            if "world" in cfg:
                model = read(d / "model.json")
                assert model["train"] + model["holdout"] == cfg["batch"] * cfg["collect"]
                assert tb.Scalars("model/loss")[-1].step == cfg["fit_steps"]


@pytest.mark.parametrize("task", ["attack", "juggle", "duel", "opening"])
def test_full_results(task):
    data = read(RESULTS / f"{task}.json")
    assert data["key"] == evaluate.EVAL_KEY and data["n"] == 2048
    base_task = "juggle" if task == "opening" else task
    if task != "opening":
        methods = evaluate.METHODS[task]
        selection = evaluate.check(BASE, task, SEEDS, methods)
        assert selection == data["selection"]
        assert plot.summarize(data) == read(RESULTS / "summary.json")[task]
        assert len(data["rows"]) == len(SEEDS) * (len(methods) * len(evaluate.LEVELS) + 3)
    else:
        assert len(data["rows"]) == len(SEEDS) * 8
        for seed in SEEDS:
            d = evaluate.folder(BASE, "juggle", "opening", seed)
            cfg, best = evaluate.verified(d)
            assert (
                cfg["base"]
                == evaluate.verified(evaluate.folder(BASE, "juggle", "large", seed))[0]["sha256"]
            )
            for k in ("skill", "court"):
                assert cfg["low" if k == "skill" else k] == evaluate.verified(BASE / k)[0]["sha256"]
            assert data["selection"][str(seed)] == dict(sha256=cfg["sha256"], validation=best)
    with np.load(RESULTS / f"{task}.npz", allow_pickle=False) as bundle:
        raw = {k: bundle[k] for k in bundle.files}
    assert all(v.shape == (len(data["rows"]), data["n"]) for v in raw.values())
    assert all(np.isfinite(v).all() for v in raw.values())
    assert len({(r["seed"], r["condition"], r["method"]) for r in data["rows"]}) == len(
        data["rows"]
    )
    for i, r in enumerate(data["rows"]):
        row = evaluate.describe(base_task, {k: v[i] for k, v in raw.items()})
        assert all(r[k] == x for k, x in row.items())
    if base_task == "juggle":
        np.testing.assert_array_equal(
            raw["strict"],
            (raw["survive"] > 0) & (raw["crosses"] >= 10) & (raw["crosses"] == raw["high"]),
        )
    elif base_task == "attack":
        np.testing.assert_array_equal(raw["strict"], (raw["down"] > 0) & (raw["target"] > 0))
    else:
        np.testing.assert_array_equal(raw["win"] - raw["loss"], raw["net"])
        assert (raw["served"].sum(1) == data["n"] // 2).all()


def test_crossplay():
    data = read(RESULTS / "cross.json")
    assert data["key"] == evaluate.CROSS_KEY and data["n"] == 2048
    assert list(combinations(data["agents"], 2)) == [(r["a"], r["b"]) for r in data["pairs"]]
    with np.load(RESULTS / "cross.npz") as a:
        net = a["outcomes"]
        assert net.shape == (45, 2048)
        assert np.isin(net, [-1.0, 0.0, 1.0]).all()
    for i, r in enumerate(data["pairs"]):
        assert (net[i] > 0).mean() == r["win"] and (net[i] < 0).mean() == r["loss"]
        assert np.mean(net[i]) == r["net"]
    assert plot.cross_summary(data) == read(RESULTS / "summary.json")["cross"]


def test_data_tables_and_matchups():
    from volley import tables

    reports = {k: read(RESULTS / f"{k}.json") for k in evaluate.METHODS}
    summary = read(RESULTS / "summary.json")
    assert Path("docs/tables.md").read_text() == tables.result(BASE, reports, summary)
    extra = read(RESULTS / "opening.json")
    meta = {
        k: {"opening": read(evaluate.folder(BASE, "juggle", "opening", k) / "config.json")}
        for k in extra["selection"]
    }
    assert summary["opening"] == plot.summarize(dict(rows=extra["rows"], selection=meta, models={}))
    for row in extra["rows"]:
        if row["method"] != "original":
            continue
        base = next(
            r
            for r in reports["juggle"]["rows"]
            if r["seed"] == row["seed"]
            and r["condition"] == row["condition"]
            and r["method"] == "large"
        )
        assert abs(base["high"] - row["high"]) < 0.01
    probe = read(RESULTS / "skill.json")
    assert probe["key"] == evaluate.PROBE_KEY and len(probe["rows"]) == 4
    for row in probe["rows"]:
        assert row["weight"] == evaluate.verified(BASE / row["model"])[0]["sha256"]
    for seed in SEEDS:
        variants = [
            evaluate.verified(evaluate.folder(BASE, "attack", m, seed))[0] for m in ("ma", "cut")
        ]
        assert variants[0]["detach"] is False and variants[1]["detach"] is True
        for k, v in variants[0].items():
            if k not in ("output", "detach", "sha256", "seconds"):
                assert variants[1][k] == v


def test_video_manifest_and_decoding():
    import subprocess

    from imageio_ffmpeg import get_ffmpeg_exe
    from PIL import Image

    from volley import record

    media = Path("docs/media")
    data = read(media / "clips.json")
    assert data["key"] == record.CLIP_KEY and set(data["rows"]) == set(record.CLIPS)
    with Image.open(media / "preview.gif") as img:
        assert img.n_frames == 24
    for name, row in data["rows"].items():
        task, method, condition, index = record.CLIPS[name]
        assert row["seed"] == 11
        assert (row["task"], row["method"], row["condition"]) == (task, method, condition)
        assert index is None or row["episode"] == index
        path = media / f"{name}.mp4"
        result = subprocess.run(
            [
                get_ffmpeg_exe(),
                "-v",
                "error",
                "-xerror",
                "-threads",
                "2",
                "-i",
                str(path),
                "-progress",
                "pipe:1",
                "-f",
                "null",
                "-",
            ],
            close_fds=False,
            capture_output=True,
            text=True,
            check=True,
        )
        count = [
            int(line.split("=")[1])
            for line in result.stdout.splitlines()
            if line.startswith("frame=")
        ]
        assert count[-1] == (row["frames"] + 3) // 4 + 17
