"""Guard obstacle novelty, aggregation and the frozen evaluation plan."""

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import cKDTree

from aer.holdout import CONTROLS, COUNT, LAYOUTS, sample
from aer.holdout_stats import by_obstruction, difference, metrics
from aer.novelty import digest, footprints, variants
from aer.task import RADIUS, contact

ASSETS = Path(__file__).parents[1] / "assets"


@pytest.mark.skipif(
    not (ASSETS / "manifest.json").exists(), reason="Source-only build, no release bundle"
)
def test_frozen_weights() -> None:
    """On a release checkout verify all training chains and room fingerprints."""
    from aer.package import verify

    manifest = verify(ASSETS)
    plan = json.loads((ASSETS / "audit.json").read_text())["layouts"]
    scores = json.loads((ASSETS / "generalization.json").read_text())
    assert manifest["weights"] == scores["weights"]
    assert manifest["prompts"] == scores["prompts_sha256"]
    for name in LAYOUTS + CONTROLS:
        assert digest(*sample(COUNT, name)) == plan[name]["sha256"]
        if name in LAYOUTS:
            for source in ("train", "validation"):
                assert plan[name][source]["overlap"] == plan[name][source]["within_20cm"] == 0


@pytest.mark.parametrize("name", LAYOUTS + CONTROLS)
def test_complete_unseen_rooms(name: str) -> None:
    """Reconstruct every evaluation room, including paired starts and goal assignments."""
    room, initial, goal, text = case = sample(COUNT, name)
    assert digest(*case) == digest(*sample(COUNT, name))
    assert not contact(room, np.stack((initial[:, :3], goal))).any()
    assert len(set(map(bytes, room))) == COUNT // 2
    np.testing.assert_array_equal(room[::2], room[1::2])
    np.testing.assert_array_equal(initial[::2], initial[1::2])
    np.testing.assert_array_equal(text[::2] ^ 1, text[1::2])
    np.testing.assert_array_equal(goal[::2, 1], np.where(room[::2, 7], room[::2, 3], room[::2, 4]))
    if name in LAYOUTS:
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


def test_blocked_stratification() -> None:
    """Passes and collisions must partition all original episodes exactly once."""
    code = np.full((2, 3, 2, COUNT // 2 * len(LAYOUTS), 2), "S")
    code[0, :, :, :, 0] = "C"
    total = metrics(code)
    split = by_obstruction(code, draws=200)
    estimates = split.pop("paired_success")
    for key in ("blocked", "clear"):
        assert estimates[key]["delta_pp"] == pytest.approx(
            -100 * split[key]["jepa"]["collision"] / split[key]["jepa"]["n"]
        )
    for name in ("jepa", "bc"):
        for key in ("n", "success", "collision"):
            assert sum(group[name][key] for group in split.values()) == total[name][key]
        assert split["blocked"][name]["n"] > split["clear"][name]["n"] > 0
