"""Check that short deadlines cannot observe later outcomes."""

import numpy as np
import pytest

from aer.deadline import score


def test_censor_future() -> None:
    """Termination at the boundary counts, but later impacts and stops are timeouts."""
    events = np.array(list("SSCFST"))
    length = np.array([160, 170, 171, 180, 205, 240])
    early, middle, *_, last = score(events, length, 240)
    assert (
        early["success"],
        early["both"],
        early["collision"],
        early["false_stop"],
        early["timeout"],
    ) == (2, 1, 0, 0, 4)
    assert (middle["collision"], middle["false_stop"], middle["timeout"]) == (1, 1, 2)
    assert last["success"] == 3 and last["timeout"] == 1
    assert early["mean_success_s"] == pytest.approx(8.25)
    with pytest.raises(ValueError):
        score(events, length, 170)
