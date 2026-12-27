"""Validate the full selection chain, retained telemetry, original motor map and films."""

from pathlib import Path

import numpy as np
import pytest
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from flarelab import challenge, core, parity

ROOT = Path("release")
RUNS = sorted(p.parent for p in ROOT.glob("*/best.pt"))
TEST = ROOT / "test"


def reader(run):
    return EventAccumulator(
        str(run / "tensorboard"), size_guidance={"scalars": 0}
    ).Reload()


@pytest.mark.parametrize("run", RUNS, ids=lambda p: p.name)
def test_validated_snapshot(run):
    config = core.read(run / "config.json")
    selection = core.read(run / "selection.json")
    history = core.read(run / "history.json")
    rows = selection["rows"]
    best = selection["best"]
    assert config["revisions"] == core.VERSIONS
    assert (
        config["training_steps"]
        == config["envs"] * config["steps"] * config["iterations"]
    )
    assert len(history) == config["iterations"] == rows[-1]["step"]
    assert (
        selection["key"] == challenge.VALID
        and selection["n"] == 64
        and selection["frames"] == 1500
    )
    assert core.digest(run / "best.pt") == selection["sha256"]
    assert max(rows, key=lambda r: r["score"]) == best
    with np.load(run / "validation.npz", allow_pickle=False) as data:
        for k in data.files:
            assert data[k].shape == (len(rows), selection["n"])
            np.testing.assert_allclose(
                data[k].mean(-1, dtype=np.float64), [r[k] for r in rows]
            )
    log = reader(run)
    for tag, records, field in (
        ("validation/score", rows, "step"),
        ("train/reward", history, "iteration"),
    ):
        points = log.Scalars(tag)
        assert [p.step for p in points] == [r[field] for r in records]
        np.testing.assert_allclose(
            [p.value for p in points],
            [r[tag.split("/")[1]] for r in records],
            atol=1e-6,
        )


def test_test_set_and_digests():
    result = core.read(TEST / "metrics.json")
    assert result["actors"] == ["upstream", *[r.name for r in RUNS]]
    assert len(RUNS) >= 2
    assert (
        result["key"] == challenge.TEST
        and result["episodes"] == 128
        and result["steps"] == 1500
    )
    assert result["scenes"] == ["normal", "gust", "lag", "combined"]
    assert (
        core.read(TEST / "summary.json")["selected"]
        == max(
            RUNS, key=lambda p: core.read(p / "selection.json")["best"]["score"]
        ).name
    )
    with np.load(TEST / "games.npz", allow_pickle=False) as raw:
        np.testing.assert_allclose(
            raw["score"], raw["passes"] + 2 * raw["survive"] - raw["unsafe"]
        )
        assert (raw["seconds"] > 0).all() and (raw["seconds"] < 15.01).all()
        assert np.isin(raw["survive"], [0, 1]).all()
        for k in raw.files:
            assert raw[k].shape == (
                len(RUNS) + 1,
                len(result["scenes"]),
                result["episodes"],
            )
            np.testing.assert_allclose(
                raw[k].mean(-1, dtype=np.float64).ravel(),
                [r[k] for r in result["rows"]],
            )
    reported = core.read(TEST / "parity.json")
    with np.load(TEST / "states.npz", allow_pickle=False) as probes:
        for i, name in enumerate(result["actors"]):
            path = core.OFFICIAL if not i else ROOT / name / "best.pt"
            assert core.digest(path) == result["weights"][name]
            checks = parity.compare(
                core.actor(path, "cpu"),
                probes["observations"][i],
                probes["angular_velocity"][i],
                probes["rpm"][i],
            )
            assert checks["states"] == reported[name]["states"] == 480
            assert checks["max_abs"] < 1e-4 and checks["rpm_max_abs"] < 5.0


def test_demo_assets():
    import imageio_ffmpeg

    films = sorted(Path("docs/media").glob("*.mp4"))
    assert len(films) >= 4
    for film in films:
        row = core.read(film.with_suffix(".json"))
        assert row["key"] == challenge.FILM
        assert row["sha256"] == core.read(TEST / "metrics.json")["weights"][row["name"]]
        frames, seconds = imageio_ffmpeg.count_frames_and_secs(str(film))
        assert row["frames"] == frames == row["steps"] // 4
        assert seconds == pytest.approx(frames / 25, abs=0.05)
        with np.load(film.with_suffix(".npz"), allow_pickle=False) as telemetry:
            assert len(telemetry["xyz"]) == row["steps"]
            assert int(telemetry["passes"][-1]) == row["passes"]
            assert np.sum(telemetry["angle"] > 75) == row["unsafe"]


def test_paired_rollout_archive():
    summary = core.read(TEST / "twin.json")
    assert summary["weights"] == core.read(TEST / "metrics.json")["weights"]
    assert summary["routes"] == 8 and summary["device"] == "cpu"
    for name in summary["weights"]:
        trace = [r for r in summary["rows"] if r["name"] == name]
        assert [r["step"] for r in trace] == list(range(1, 201))
        assert max(r["event_mismatch"] for r in trace) == 0
        assert max(r["max_load_m"] for r in trace) < 1e-3
        assert max(r["max_uav_m"] for r in trace) < 1e-3


def test_stability_batch():
    previous = core.read(ROOT / "stability/metrics.json")
    main = core.read(TEST / "metrics.json")
    assert previous["actors"] == [n for n in main["actors"] if n != "guard-2048-s2"]
    assert previous["key"] == main["key"] == challenge.TEST
    assert previous["episodes"] == main["episodes"]
    assert all(main["weights"][k] == v for k, v in previous["weights"].items())
    with np.load(ROOT / "stability/games.npz", allow_pickle=False) as raw:
        for k in raw.files:
            np.testing.assert_allclose(
                raw[k].mean(-1, dtype=np.float64).ravel(),
                [r[k] for r in previous["rows"]],
            )
