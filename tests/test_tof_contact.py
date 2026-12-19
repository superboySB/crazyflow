"""Check the direction-independent contact query against known voxel boxes."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.audit_contact import nearest_voxel


def test_box_distances_and_axis_mapping():
    # Occupied [2, 3, 5] column in native Habitat coordinates with nonzero grid origin.
    sensor = SimpleNamespace(
        _columns=np.zeros((8, 11), dtype=int),
        _occupied=np.zeros((2, 6), dtype=bool),
        _origin=np.array([10, 100, -10]),
    )
    sensor._columns[2, 5] = 1
    sensor._occupied[1, 3] = True
    center = np.array([12.5, 4.5, 103.5, 0]) * 0.04
    assert nearest_voxel(sensor, center) == pytest.approx(0)
    offset = center + [0.05, 0, -0.06, 1.0]
    assert nearest_voxel(sensor, offset) == pytest.approx(0.05)
    assert nearest_voxel(sensor, offset, radius=0.049) is None
    assert nearest_voxel(sensor, center + [0, 0.6, 0, -0.2]) is None
    sensor._occupied[:] = False
    assert nearest_voxel(sensor, center) is None
