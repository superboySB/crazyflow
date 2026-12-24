"""Check the slalom generator and demonstrations on training and validation rooms only."""

import numpy as np
import pytest

from aer import slalom
from aer.physics import Flight
from aer.task import RADIUS, STEPS, arrived, attitude, contact, obstruction, sample, teacher


def test_paired_splits_and_prefixes() -> None:
    """Separate all random streams and keep room identities when increasing the batch size."""
    assert set(slalom.SEEDS) == {
        "train",
        "validation",
        "test",
        "shift",
        "final",
        "hard",
        "confirm",
        "repeat",
    }
    assert len(set(slalom.SEEDS.values())) == len(slalom.SEEDS)
    with pytest.raises(ValueError, match="even"):
        slalom.sample(3, "train")
    seen = set()
    for split, index in (("train", 0), ("train", 1), ("validation", 0)):
        cases = sample(128, split, index, layout="slalom")
        scene, state, goal, command = cases
        for field, prefix in zip(cases, slalom.sample(6, split, index), strict=True):
            np.testing.assert_array_equal(field[:6], prefix)
        rooms = set(map(tuple, scene[::2]))
        assert len(rooms) == 64 and rooms.isdisjoint(seen)
        seen.update(rooms)
        assert scene.shape == (128, 23)
        np.testing.assert_array_equal(scene[::2], scene[1::2])
        np.testing.assert_array_equal(state[::2], state[1::2])
        np.testing.assert_array_equal(command[::2] ^ 1, command[1::2])
        left = (command % 2 == 0) == (scene[:, 7] == 1)
        np.testing.assert_array_equal(goal[:, 1], np.where(left, scene[:, 3], scene[:, 4]))
        assert command.max() < (12 if split == "train" else 2)


def test_two_required_turns() -> None:
    """Both cabinets reach opposite walls. Neither the centreline nor the ceiling is open."""
    scene, start, goal, _ = slalom.sample(256, "train")
    assert (scene[:, 9] * scene[:, 19] < 0).all()
    assert obstruction(scene, start, goal).all()
    assert not contact(scene, np.stack((start[:, :3], goal))).any()
    for j in (8, 18):
        bx, by, _, hy, height = scene[:, j : j + 5].T
        np.testing.assert_allclose(np.abs(by) + hy, scene[:, 1], atol=1e-6)
        assert (hy > np.abs(by)).all()
        assert ((height >= 2.12) & (height <= 2.30)).all()
        assert ((scene[:, 2] > height) & (scene[:, 2] - height < 2 * RADIUS)).all()
        through = np.stack((bx, np.zeros_like(bx), scene[:, 2] - RADIUS), axis=1)
        assert contact(scene, through[None]).all()
        through[:, 1] = by - np.sign(by) * (hy + 0.30)
        assert not contact(scene, through[None]).any()


def test_visual_door_choice() -> None:
    """The opening manoeuvre is shared, and both door colours are visible at the fork."""
    torch = pytest.importorskip("torch")
    from aer.render import render

    scene, state, goal, _ = slalom.sample(16, "validation")
    initial = teacher(scene, state, goal)
    np.testing.assert_array_equal(initial[::2], initial[1::2])
    state[:, 0] = scene[:, 18] + scene[:, 20] - 0.17
    state[:, 1] = scene[:, 19] - np.sign(scene[:, 19]) * (scene[:, 21] + 0.49)
    state[:, 2] = 1.99
    state[:, 3:] = 0
    red, green, blue = render(torch.from_numpy(scene), torch.from_numpy(state)).float().unbind(1)
    assert ((red > 2.5 * green).sum((1, 2)) > 10).all()
    assert ((blue > 2.5 * red).sum((1, 2)) > 10).all()
    turn = teacher(scene, state, goal)
    assert (turn[::2, 0] * turn[1::2, 0] < 0).all()


def test_crazyflow_slalom() -> None:
    """Fly the validated demonstration loop, checking every 500 Hz trace sample."""
    pytest.importorskip("crazyflow", exc_type=ImportError)
    scene, state, goal, _ = sample(16, "validation", layout="slalom")
    flight = Flight(state)
    dwell = np.zeros(len(scene), int)
    try:
        for _ in range(STEPS):
            action = teacher(scene, state, goal)
            assert action.dtype == np.float32 and (np.abs(action) <= 1).all()
            state = flight.step(attitude(action))
            assert not contact(scene, flight.trace).any()
            dwell = np.where(arrived(state, goal), dwell + 1, 0)
    finally:
        flight.close()
    assert (dwell >= 10).all()
