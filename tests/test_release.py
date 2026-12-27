"""Reconcile checkpoints, raw TensorBoard records and per-episode statistics."""

import hashlib
import json
import struct

import numpy as np
import pytest
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.summary.writer.record_writer import masked_crc32c

from lift import source
from lift.evaluate import KEY, SUITES, summary
from lift.train import VALIDATION_KEY

ROOT = source.ROOT / "release"
MAIN = {"residual": (11, 29, 47), "tuned": (11, 29, 47), "ippo": (11,), "compact": (11,)}
FLEETS = {"single": 1, "trio": 3, "free": 1}
RUNS = [(m, s) for m, seeds in MAIN.items() for s in seeds] + [(m, 11) for m in FLEETS]


def read(path):
    return json.loads(path.read_text())


def records(path):
    [stream] = (path / "tensorboard").glob("events.out.tfevents.*")
    result = {}
    with stream.open("rb") as f:
        while raw := f.read(8):
            assert struct.unpack("<I", f.read(4))[0] == masked_crc32c(raw)
            event = f.read(struct.unpack("<Q", raw)[0])
            assert struct.unpack("<I", f.read(4))[0] == masked_crc32c(event)
            e = Event.FromString(event)
            for v in e.summary.value:
                assert np.isfinite(v.simple_value)
                metric = result.setdefault(v.tag, {})
                assert e.step not in metric
                metric[e.step] = v.simple_value
    return result


@pytest.mark.parametrize(("method", "seed"), RUNS)
def test_checkpoint_and_tensorboard(method, seed):
    folder = ROOT / method / str(seed)
    cfg = read(folder / "config.json")
    assert cfg["validation_key"] == VALIDATION_KEY != KEY
    assert cfg["seed"] == seed and cfg["quads"] == FLEETS.get(method, 2)
    history = read(folder / "selection.json")
    best = history["best"]
    assert best == max(history["history"], key=lambda x: x["quality"])
    hist = records(folder)
    q = hist["validation/quality"]
    assert list(q) == [x["step"] for x in history["history"]]
    assert best["step"] == max(q, key=q.get)
    assert max(q) == cfg["iterations"]
    for row in history["history"]:
        assert q[row["step"]] == row["quality"]
        assert 0 <= row["within20"] <= row["survival"] <= 1
    with np.load(folder / "best.npz") as ckpt:
        assert int(ckpt["step"]) == best["step"] and int(ckpt["n"]) == cfg["quads"]
        assert ckpt["w3"].shape == (64, 4)
        if method == "tuned":
            parent = ROOT / "residual" / str(seed)
            assert cfg["parent_step"] == read(parent / "selection.json")["best"]["step"]
            np.testing.assert_array_equal(ckpt["gains"], best["gains"])
            with np.load(parent / "best.npz") as anchor:
                for k in range(4):
                    for key in (f"w{k}", f"b{k}"):
                        np.testing.assert_array_equal(ckpt[key], anchor[key])
            steps = hist["search/steps"]
            width = cfg["groups"] * cfg["batch"]
        else:
            assert cfg["official"] == source.REV
            steps = hist["train/steps"]
            width = cfg["envs"] * cfg["chunks"]
            if method in MAIN:
                assert width * cfg["horizon"] * cfg["iterations"] == 1048576000
    assert len(steps) == cfg["iterations"]
    assert steps[cfg["iterations"]] == width * cfg["horizon"] * cfg["iterations"]


@pytest.mark.parametrize("task", ["test", *(f"test-{k}" for k in FLEETS)])
def test_paired_records(task):
    path = ROOT / task
    data = read(path / "scores.json")
    n = data["count"]
    assert data["key"] == KEY
    assert data["source"] == source.REV
    if task == "test":
        assert n == 512 and tuple(data["results"]) == SUITES
        assert set(data["selected"]) == {"geometric"} | {
            f"{m}_{s}" for m, seeds in MAIN.items() for s in seeds
        }
    else:
        family = task.removeprefix("test-")
        assert data["quads"] == FLEETS[family]
        assert set(data["selected"]) == {"geometric", "transfer_11", family + "_11"}
    for tag, step in data["selected"].items():
        if tag == "geometric":
            assert step == 0
            continue
        method, seed = tag.split("_")
        if method == "transfer":
            method = "residual"
        expected = read(ROOT / method / seed / "selection.json")
        assert expected["best"]["step"] == step
    with np.load(path / "outcomes.npz") as outcomes:
        for name, models in data["results"].items():
            cfg = data["scenarios"][name]
            initial = outcomes[name + "__initial__qpos"]
            assert hashlib.sha256(initial.tobytes()).hexdigest() == cfg["initial_sha256"]
            np.testing.assert_array_equal(initial[:, 2], outcomes[name + "__initial__height"])
            assert outcomes[name + "__initial__thrust"].shape == (n, data["quads"], 4)
            elapsed = cfg["episode_length"]
            for tag, record in models.items():
                prefix = name + "__" + tag + "__"
                rows = {
                    k[len(prefix) :]: outcomes[k] for k in outcomes.files if k.startswith(prefix)
                }
                assert all(v.shape == (n,) for v in rows.values())
                assert summary(rows) == record
                ok = rows["survived"]
                first = rows["first_failure"]
                assert np.all((first >= 0) & (first <= elapsed))
                assert np.array_equal(first == elapsed, ok)
                assert np.array_equal(rows["code"] == 0, ok)
                for key in ("final", "rmse"):
                    assert np.array_equal(np.isnan(rows[key]), ~ok)
                metric = rows["rmse" if name == "figure_eight" else "final"]
                assert np.array_equal(
                    rows["success"], metric < (0.35 if name == "figure_eight" else 0.20)
                )
                assert np.array_equal(rows["strict"], metric < 0.1)
                cost = rows["penalized"]
                assert np.all((cost <= 3) & (cost >= 3 * (1 - first / elapsed) - 1.0e-5))


@pytest.mark.parametrize("name", ["anchor", "actor", *FLEETS])
def test_original_interface(name):
    path = ROOT / (name + ".tflite")
    meta = read(path.with_suffix(".json"))
    assert path.read_bytes()[4:8] == b"TFL3"
    assert max(meta["max_absolute_error"].values()) <= 1e-5
    assert meta["dimension"] == 28 + 3 * (meta["quads"] - 1)
    with np.load(source.resolve(meta["source"])) as policy:
        assert int(policy["step"]) == meta["step"]
        assert str(policy["mode"]) == meta["mode"]
    if name == "actor":
        experiments = [ROOT / "tuned" / str(seed) for seed in MAIN["tuned"]]
        best = max(experiments, key=lambda path: read(path / "selection.json")["best"]["quality"])
        expected = read(best / "selection.json")["best"]["quality"]
        matching = [
            path
            for path in experiments
            if read(path / "selection.json")["history"][0]["quality"] == expected
        ]
        if matching:
            best = ROOT / "residual" / matching[0].name
        assert source.resolve(meta["source"]) == best / "best.npz"


@pytest.mark.parametrize(("method", "seed"), [(m, s) for m, seeds in MAIN.items() for s in seeds])
def test_official_rollouts(method, seed):
    ref = ROOT / "official" / method / str(seed)
    path = ref / "actor.tflite"
    if (method, seed) == ("residual", 11):
        path = ROOT / "anchor.tflite"
    elif (method, seed) == ("tuned", 47):
        path = ROOT / "actor.tflite"
    meta = read(path.with_suffix(".json"))
    assert source.resolve(meta["source"]) == ROOT / method / str(seed) / "best.npz"
    assert max(meta["max_absolute_error"].values()) < 1e-5
    vals = read(ref / "reference.json")
    assert vals["model_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert vals["number"] == 1000
    with np.load(ref / "reference.npz") as traces:
        first, late = traces["first"], traces["late"]
        assert np.sum(first > len(first) - 1) == vals["first_done_after_batch"]
        assert np.sum(first == 2499) == vals["no_early_done"]
        assert np.sum(late < 0.20) == vals["recovery"]
        assert np.array_equal(np.isnan(late), first != 2499)


@pytest.mark.parametrize("method", ["ippo", "residual", "tuned"])
def test_cable_sensitivity(method):
    def trial(root):
        folder = ROOT / root / method / "11"
        return read(folder / "reference.json")

    a = trial("official")
    b = trial("cable35")
    assert a["number"] == b["number"] == 1000
    assert a["model_sha256"] == b["model_sha256"]
    assert a["seed"] == b["seed"] == 0
    assert a["episode"]["cable_length"] == 0.30
    assert {**a["episode"], "cable_length": 0.35} == b["episode"]
    with np.load(ROOT / "cable35" / method / "11/reference.npz") as data:
        assert int(np.sum(data["late"] < 0.20)) == b["recovery"]


def test_scale_and_parity():
    for name in ("parity", "parity-1", "parity-3", "parity-free"):
        p = read(ROOT / (name + ".json"))
        assert p["commit"] == source.REV
        assert p["steps"] == 128 and p["max_abs_error"]["done"] == 0
        assert p["max_abs_error"]["qpos"] < 5.0e-5
    speed = read(ROOT / "scale.json")
    assert [r["worlds"] for r in speed["samples"]] == [512, 2048, 8192, 16384, 32768]
    for r in speed["samples"]:
        assert len(r["seconds"]) == 20
        assert r["rate"] == pytest.approx(speed["horizon"] * r["worlds"] / np.median(r["seconds"]))


def test_published_viewer():
    page = (source.ROOT / "docs/media/replay.html").read_text()
    data, _ = json.JSONDecoder().raw_decode(page.split("const data=", 1)[1])
    scores = read(ROOT / "test/scores.json")
    assert data["count"] == 512 and data["left"] == "tuned_47"
    assert list(data["scenes"]) == list(SUITES)
    with np.load(ROOT / "test/outcomes.npz") as results:
        for name, scene in data["scenes"].items():
            assert set(scene["methods"]) == set(scores["selected"])
            for tag, methods in scene["methods"].items():
                key = f"{name}__{tag}__"
                assert len(methods["runs"]) == 4
                assert methods["first"] == results[key + "first_failure"].tolist()
                assert methods["code"] == "".join(str(i) for i in results[key + "code"])
                assert methods["success"] == "".join(str(int(i)) for i in results[key + "success"])


def test_published_movies():
    import imageio.v3 as imageio
    from PIL import Image

    media = source.ROOT / "docs/media"
    with Image.open(media / "figure.gif") as gif:
        assert gif.n_frames == 100 and gif.info["duration"] == 80
    for name, seconds in {
        "figure": 20,
        "recovery": 20,
        "heavy": 10,
        "noisy": 10,
        "original": 8,
        "failure": 2.44,
        "single": 20,
        "trio": 20,
        "free": 10,
    }.items():
        meta = imageio.immeta(media / (name + ".mp4"), plugin="FFMPEG")
        assert meta["fps"] == 25 and meta["codec"] == "h264"
        assert meta["duration"] == pytest.approx(seconds, abs=0.04)
