"""Guard obstacle novelty, aggregation and the frozen evaluation plan."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import cKDTree

from aer.holdout import CONTROLS, COUNT, LAYOUTS, sample
from aer.holdout_stats import difference, metrics
from aer.novelty import digest, footprints, variants
from aer.task import RADIUS, contact

ASSETS = Path(__file__).parents[1] / "assets"


def test_frozen_weights() -> None:
    """Each released training seed must be byte-identical to the pre-evaluation record."""
    old = json.loads((ASSETS / "challenge.json").read_text())["policies"]
    for name in ("exit", "exit-bc"):
        for suffix in ("", "-s1", "-s2"):
            record = old[name + suffix + ":final"]
            assert (
                hashlib.sha256(
                    (ASSETS / ("slalom-" + name + suffix + ".pt")).read_bytes()
                ).hexdigest()
                == record["sha256"]
            )


@pytest.mark.parametrize("name", LAYOUTS + CONTROLS)
def test_complete_unseen_rooms(name: str) -> None:
    """Reconstruct every evaluation room, including paired starts and goal assignments."""
    plan = json.loads((ASSETS / "generalization.json").read_text())["audit"]["layouts"][name]
    room, initial, goal, text = case = sample(COUNT, name)
    assert digest(*case) == plan["sha256"]
    assert not contact(room, np.stack((initial[:, :3], goal))).any()
    assert len(set(map(bytes, room))) == COUNT // 2
    np.testing.assert_array_equal(room[::2], room[1::2])
    np.testing.assert_array_equal(initial[::2], initial[1::2])
    np.testing.assert_array_equal(text[::2] ^ 1, text[1::2])
    np.testing.assert_array_equal(goal[::2, 1], np.where(room[::2, 7], room[::2, 3], room[::2, 4]))
    if name in LAYOUTS:
        for source in ("train", "validation"):
            assert plan[source]["overlap"] == plan[source]["within_20cm"] == 0
        for j in (8, *range(18, room.shape[1], 5)):
            free = room[:, 2] - room[:, j + 4]
            assert ((free > 0) & (free < 2 * RADIUS)).all()
            assert (np.abs(room[:, j + 1]) + room[:, j + 3] < room[:, 1] + 1e-5).all()


def test_geometry_ignores_appearance_and_order() -> None:
    """Match layouts even if room dimensions, appearance or cabinet order change."""
    room = sample(2, "islands")[0][:1]
    mirror = room.copy()
    mirror[:, 13:18] = 1.0
    mirror[:, :8] += 1
    mirror[:, 8:13], mirror[:, 18:23] = room[:, 18:23], room[:, 8:13]
    mirror[:, [9, 19]] *= -1
    tree = cKDTree(variants(footprints(room)))
    assert tree.query(footprints(mirror).ravel(), p=np.inf)[0] < 1e-6
    mirror[:, 8] += 0.11
    assert tree.query(footprints(mirror).ravel(), p=np.inf)[0] == pytest.approx(0.11, abs=1e-6)


def test_room_unit_and_paired_stats() -> None:
    """A single fully successful room counts once for both commands per mode and seed."""
    code = np.full((2, 3, 2, 4, 2), "S")
    code[1, :, :, 1, :] = "C"
    bc = metrics(code)["bc"]
    assert (bc["n"], bc["success"], bc["both"], bc["collision"]) == (48, 36, 18, 12)
    d = difference(code[None], draws=1000)
    assert d["S"]["delta_pp"] == 25 and d["C"]["delta_pp"] == -25
    assert d["S"]["ci95_pp"][0] == 0
