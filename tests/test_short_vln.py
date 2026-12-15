from types import SimpleNamespace

import numpy as np
import pytest

from scale_nav.short_vln import frame_labels, path_length, resize_rgb, select, windows


def demo(key, scene, split, n, step):
    return SimpleNamespace(
        episode_id=key, scene_id=scene, split=split, actions=np.tile([step, 0, 0.1], (n, 1))
    )


def test_short_selection_uses_translation_and_held_out_scenes():
    train = demo("t", "a", "train", 60, 0.1)
    val = demo("v", "b", "val", 40, 0.16)
    far = demo("f", "a", "train", 50, 0.15)
    long = demo("l", "a", "train", 61, 0.05)
    assert path_length(train.actions) == pytest.approx(6.0)
    assert select([train, val, far, long], set("tvfl")) == [train, val]
    with pytest.raises(ValueError, match="scene-disjoint"):
        select([train, val], {"t"})
    val.scene_id = "a"
    with pytest.raises(ValueError, match="scene-disjoint"):
        select([train, val], {"t", "v"})


def test_all_windows_preserve_terminal_and_history_boundaries():
    segments = [{"start": 0, "frames": 5}, {"start": 8, "frames": 4}]
    idx = windows(segments)
    np.testing.assert_array_equal(idx, [[0, 1, 2, 3], [1, 2, 3, 4], [8, 9, 10, 11]])
    a = np.arange(12, dtype=np.float32).reshape(4, 3)
    prev, actual, stop = frame_labels(a)
    np.testing.assert_array_equal(prev[0], np.zeros(3))
    np.testing.assert_array_equal(prev[1:], a)
    np.testing.assert_array_equal(actual[~stop], a)
    np.testing.assert_array_equal(stop, [False] * 4 + [True])


def test_rgb_reduction_preserves_channels():
    x = np.zeros((288, 512, 3), dtype=np.uint8)
    x[:, :, 0] = 255
    y = resize_rgb(x)
    assert y.shape == (3, 144, 256) and y.dtype == np.uint8
    assert (y[0] == 255).all() and not y[1:].any()
    with pytest.raises(ValueError):
        resize_rgb(x.astype(np.float32))
