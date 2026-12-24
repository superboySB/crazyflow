"""Extra supervision must change the teacher while preserving paired training cases."""

import numpy as np
import pytest

from aer.match import select
from aer.task import sample, teacher


def test_match_training_banks() -> None:
    """Filtering differs by teacher. Keep identical room and language rows in the same order."""
    scene, initial, goal, command = sample(16, "train", layout="screen")

    def subset(rows: list[int]) -> dict:
        return {"scene": scene[rows], "instruction": command[rows]}

    assert select(subset([3, 2, 6, 8]), subset([4, 8, 6, 2])) == ([1, 2, 3], [3, 2, 1])
    with pytest.raises(ValueError, match="Duplicate"):
        select(subset([0, 0]), subset([0, 2]))
    with pytest.raises(ValueError, match="No matching"):
        select(subset([0]), subset([1]))
    initial[:, 2] = 2.21
    assert not np.allclose(
        teacher(scene, initial, goal, high=True), teacher(scene, initial, goal, loft=True)
    )


@pytest.mark.parametrize("layout", ["mixed", "tall", "slalom", "parallel"])
def test_confirm_split(layout: str) -> None:
    """Follow-up tests draw new rooms and use test-only instruction templates."""
    scene, _, _, prompt = sample(256, "confirm", layout=layout)
    assert prompt.min() >= 12
    for split in ("train", "validation", "final", "hard"):
        other = sample(256, split, layout=layout)[0]
        assert set(map(bytes, scene)).isdisjoint(map(bytes, other))
    if layout == "tall":
        assert np.all((scene[:, 12] >= 2.13) & (scene[:, 12] <= 2.27))


def test_post_cabinet_corrections() -> None:
    """Both goal colours use the same physically valid recovery pose on one side."""
    from aer.data import exit_cases
    from aer.task import RADIUS, contact

    room, state, goal, text = exit_cases(1024, "train", 0)
    assert not contact(room, state[None, :, :3]).any()
    assert (state[:, 0] > room[:, 8] + room[:, 10] + RADIUS).all()
    np.testing.assert_array_equal(state[::2], state[1::2])
    np.testing.assert_array_equal(text[::2] ^ 1, text[1::2])
    assert ((goal[:, 1] * state[:, 1] > 0).reshape(-1, 2).sum(1) == 1).all()
    assert text.max() < 12
    with pytest.raises(ValueError):
        exit_cases(8, "repeat", 0)


def test_independent_recovery_draw() -> None:
    """A new draw changes geometry, with identical layout and prompt distributions."""
    for layout in ("slalom", "parallel", "tall", "mixed"):
        scene, _, _, prompt = sample(1024, "repeat", 1, layout=layout)
        original, _, _, before = sample(1024, "repeat", 0, layout=layout)
        assert set(map(bytes, scene)).isdisjoint(map(bytes, original))
        np.testing.assert_array_equal(prompt, before)
