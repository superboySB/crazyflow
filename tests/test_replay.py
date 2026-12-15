from types import SimpleNamespace

import numpy as np
import pytest

from scale_nav.data import Episode
from scale_nav.replay import write_episode


def test_replay_cache_integrity(tmp_path):
    ep = Episode(
        "demo/scene/segment",
        "scene",
        "train",
        "approach",
        np.ones((3, 3)),
        np.tile([1.0, 0.0, 0.0, 0.0], (3, 1)),
        np.zeros((2, 3)),
        70.0,
        0.35,
    )
    gradient = np.broadcast_to(np.arange(512, dtype=np.uint8)[None, :, None], (288, 512, 3))
    camera = SimpleNamespace(rgb=lambda *args: gradient)
    row = write_episode(ep, camera, tmp_path, "scene_hash")
    assert row == write_episode(ep, None, tmp_path, "scene_hash")
    with pytest.raises(ValueError, match="Different source"):
        write_episode(ep, None, tmp_path, "other_hash")
    (tmp_path / row["video"]).write_bytes(b"truncated")
    with pytest.raises(ValueError, match="Corrupt cache"):
        write_episode(ep, None, tmp_path, "scene_hash")
