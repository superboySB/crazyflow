"""Confirm the independent split without invoking any camera, controller or model."""

from hashlib import sha256

import numpy as np
import pytest

from rgb_yopo import confirmation, routes


@pytest.fixture(scope="module")
def held_back():
    return confirmation.routes()


def test_confirmation_split_is_fixed_and_balanced(held_back):
    families = confirmation.SHORT + confirmation.LONG
    assert len(held_back) == 8 * 32
    assert len(set(families)) == 8
    assert set(families).isdisjoint(routes.SHORT + routes.LONG + routes.DEV_SHORT + routes.DEV_LONG)
    assert len(set(confirmation.SHORT) & set(confirmation.INDOOR)) == 2
    assert len(set(confirmation.LONG) & set(confirmation.INDOOR)) == 2
    for i, family in enumerate(families):
        group = held_back[32 * i : 32 * (i + 1)]
        assert sum(r.blocked for r in group) == 16
        for j, r in enumerate(group):
            assert r.seed == 1_270_000 + i * 1000 + j
            assert r.family == family
            assert r.blocked == bool(j % 2)
            assert r.short == (i < 4)
            assert r.seconds == (25 if i < 4 else 50)
            low, high = (2.8, 4.85) if i < 4 else (8.3, 12.6)
            assert low <= np.linalg.norm(r.start - r.goal) <= high

    # Freeze every generated start, goal, box, colour and witness, in split order.
    digest = sha256("".join(r.fingerprint for r in held_back).encode("ascii"))
    assert digest.hexdigest() == "0971a9feb5782955bd22159d5c86b7a8697943d2703dc8d4a996545adc7dbf8d"
    proof = sha256(b"".join(r.witness.astype("<f4").tobytes() for r in held_back))
    assert proof.hexdigest() == "cead78746ebbe52d1e32066b9bae5b759404c6dacdec60d10648d9f99f562a03"


def test_confirmation_level_bypass_and_direct_path(held_back):
    geometry = {r.boxes[:, :6].tobytes() for r in held_back}
    assert len(geometry) == 256
    for r in held_back:
        r.check()
        np.testing.assert_array_equal(r.witness[0], r.start)
        np.testing.assert_array_equal(r.witness[-1], r.goal)
        np.testing.assert_array_equal(r.witness[:, 2], r.start[2])
        assert np.isfinite(r.boxes).all() and r.boxes.dtype == np.float32
        assert (r.boxes[:, 6:] > 0).all() and (r.boxes[:, 6:] < 1).all()
        # Cross-check the exact slab test by sampling the physical centreline up
        # to the goal sphere, independently of the construction of the witness.
        vector = r.goal - r.start
        end = r.goal - vector * (routes.TOLERANCE / np.linalg.norm(vector))
        line = np.linspace(r.start, end, 512)
        delta = abs(line[:, None, :] - r.boxes[:, :3]) - r.boxes[:, 3:6]
        if r.blocked:
            assert (delta < 0).all(-1).any()
        else:
            assert np.linalg.norm(delta.clip(min=0), axis=-1).min() > routes.RADIUS


def test_paint_has_no_effect_on_geometry(held_back):
    for route in held_back:
        changed = confirmation._paint(route.boxes[:, :6], route.seed + 1)
        np.testing.assert_array_equal(changed[:, :6], route.boxes[:, :6])
        assert not np.array_equal(changed[:, 6:], route.boxes[:, 6:])
