"""Check the artifacts published with this branch, without network access."""

import csv
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from pilot import net, task


def test_runs_and_selection():
    root = Path("release")
    results = {}
    for config in sorted(root.glob("*/config.json")):
        run = config.parent
        c = json.loads(config.read_text())
        assert c["task"] == task.TITLE
        method, weights = net.load(run / "best.npz")
        assert method == c["method"]
        assert all(np.isfinite(t).all() for layer in weights for t in layer)
        hist = [json.loads(s) for s in (run / "history.jsonl").read_text().splitlines()]
        history = [r for r in hist if r["section"] == "validation"]
        assert history[-1]["step"] == c["steps"]
        scores = [r["error"] + task.ERROR * (1.0 - r["success"]) for r in history]
        best = json.loads((run / "best.json").read_text())
        ix = int(np.argmin(scores))
        assert history[ix]["step"] == best["step"]
        np.testing.assert_allclose(scores[ix], best["loss"], atol=5.0e-6)
        if c["init"]:
            assert (root / Path(c["init"]).parent.name / "best.npz").is_file()
        results[run.name] = best["loss"]
        events = EventAccumulator(str(run)).Reload()
        for tag in ("validation/error", "validation/success", "train/reward"):
            assert events.Scalars(tag)[-1].step == c["steps"]
    selected = (root / "analysis/selected.txt").read_text().strip()
    assert results and results[selected] == min(results.values())


def test_flights_and_videos():
    path = Path("release/test")
    with (path / "metrics.csv").open() as f:
        table = list(csv.DictReader(f))
    with np.load(path / "flights.npz", allow_pickle=False) as data:
        assert len(table) + 1 == len(data.files)
        cols = data["columns"].tolist()
        for row in table:
            values = data["/".join(row[k] for k in ("actor", "task", "level"))]
            assert values.shape == (int(row["n"]), len(cols))
            assert np.isfinite(values).all()
            np.testing.assert_allclose(values.mean(0), [float(row[k]) for k in cols], atol=2.0e-6)
    for case in task.VIDEOS:
        base = Path("docs/media") / case
        meta = json.loads(base.with_suffix(".json").read_text())
        assert meta["seed"] == 86214
        frames = imageio_ffmpeg.read_frames(
            str(base.with_suffix(".mp4")), output_params=["-threads", "2"]
        )
        assert tuple(next(frames)["size"]) == (1280, 720)
        assert sum(1 for _ in frames) == 250


def test_latency_video():
    path = Path("docs/media/star-stress-80ms")
    meta = json.loads(path.with_suffix(".json").read_text())
    assert meta["forecast"] and meta["delay"] == 80 and meta["seed"] == 19216
    frames = imageio_ffmpeg.read_frames(str(path.with_suffix(".mp4")), output_params=["-threads", "2"])
    next(frames)
    assert sum(1 for _ in frames) == 250
