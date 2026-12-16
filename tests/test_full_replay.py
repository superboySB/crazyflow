"""Exercise the real video writer, full pack, audit and terminal boundaries on CPU."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from scale_nav.data import Episode
from scale_nav.replay import write_episode
from scripts import check_full
from scripts.pack_full import pack


def episode(scene, split):
    return Episode(
        f"demo/{scene}/segment",
        scene,
        split,
        "approach",
        np.ones((5, 3), dtype=np.float32),
        np.tile([1.0, 0.0, 0.0, 0.0], (5, 1)),
        np.arange(12, dtype=np.float32).reshape(4, 3) / 100,
        70.0,
        0.35,
    )


def test_contrast_policy(tmp_path):
    ep = episode("one", "train")
    for level, tolerant in [(210, False), (0, False), (0, True)]:
        camera = SimpleNamespace(
            rgb=lambda *_, level=level: np.full((288, 512, 3), level, np.uint8)
        )
        with pytest.raises(ValueError, match="Invalid RGB"):
            write_episode(ep, camera, tmp_path, "sha", allow_low_contrast=tolerant)


def test_pack_in_annotation_order_and_audit(tmp_path, monkeypatch):
    scenes = {"b": [episode("b", "val")], "a": [episode("a", "train")]}
    monkeypatch.setattr(check_full, "full_scenes", lambda source: scenes)
    receipts = tmp_path / "rendered"
    receipts.mkdir()
    for scene in sorted(scenes):
        ep = scenes[scene][0]
        image = np.full((288, 512, 3), 210 if scene == "a" else 70, dtype=np.uint8)
        if scene == "b":
            image[:, :128] = 120
        camera = SimpleNamespace(rgb=lambda *_, image=image: image)
        write_episode(ep, camera, tmp_path / "simulation", "sha", allow_low_contrast=True)
        receipt = {"scene": scene, "episodes": [ep.episode_id], "frames": 5, "sha256": "sha"}
        (receipts / f"{scene}.json").write_text(json.dumps(receipt))
        (tmp_path / f"{scene}.gs.sha256").write_text("sha")
    pack(scenes, tmp_path, poll=0)
    report = check_full.audit(None, tmp_path, scenes=tmp_path, decode_all=True)
    assert report["decoded_frames_checked"] == 10
    assert report["actions"] == 8
    assert report["low_contrast_frames"] == 5
    assert report["summary"]["train"]["windows"] == 2
    with pytest.raises(FileExistsError):
        pack(scenes, tmp_path, poll=0)
    (tmp_path / "pack" / "labels.npz").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        check_full.audit(None, tmp_path)
