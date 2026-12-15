"""Ensure the official loader check cannot accidentally mix validation data or stale renders."""

import json
from urllib.parse import quote

import numpy as np
import pytest

from scale_nav.data import Episode
from scripts import check_caches


def test_subset_freezes_replay_and_checks_actions(tmp_path, monkeypatch):
    inputs = tmp_path / "inputs"
    run = tmp_path / "run"
    run.mkdir()
    key = "batch/scene/training"
    source = inputs / key
    source.mkdir(parents=True)
    ep = Episode(key, "scene", "train", "go", np.zeros((4, 3)), None, np.ones((3, 3)), 69, 0.35)

    def load(root, split):
        assert split == "train"
        return [ep]

    monkeypatch.setattr(check_caches, "load_episodes", load)
    meta = {
        "key": key,
        "video": key + "/video.mp4",
        "actions": key + "/actions.npy",
        "scene": "scene",
        "episode": quote(key, safe=""),
        "canonical": "go",
        "num_frames": 4,
    }
    rows = [meta, {"key": "batch/scene/validation"}]
    (inputs / "awm_meta.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (inputs / "train.txt").write_text(key + "\n")
    video = source / "video.mp4"
    video.write_bytes(b"frames")
    np.save(source / "actions.npy", ep.actions)
    args = ("source", inputs, run, "scene", 1)
    check_caches.select_actions(*args)
    assert json.loads((run / "awm_meta.jsonl").read_text()) == meta
    assert (run / "train.txt").read_text() == key + "\n"
    video.write_bytes(b"changed")
    with pytest.raises(ValueError, match="videos changed"):
        check_caches.select_actions(*args)
    np.save(source / "actions.npy", -ep.actions)
    with pytest.raises(AssertionError):
        check_caches.select_actions(*args)
    (inputs / "train.txt").write_text("")
    with pytest.raises(ValueError, match="training replays"):
        check_caches.select_actions(*args)
