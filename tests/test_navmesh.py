import struct

import numpy as np
import pytest

from scale_nav.navmesh import NavMesh


@pytest.fixture
def nav_file(tmp_path):
    # Six polygons form an outer 6x4 rectangle with a 2x2 central hole.
    # A detached island and disabled polygon exercise the Detour flags.
    polygons = [
        (0, 0, 2, 4, 1),
        (2, 3, 4, 4, 1),
        (4, 0, 6, 4, 1),
        (2, 0, 4, 1, 1),
        (2, 1, 4, 3, 4),
        (7, 0, 8, 1, 1),
    ]
    buf = bytearray(204)
    struct.pack_into("<4sii", buf, 0, b"TESM", 2, 1)
    struct.pack_into("<4sI16xii", buf, 104, b"VAND", 7, len(polygons), 4 * len(polygons))
    for x, z, xx, zz, _ in polygons:
        for a, b in ((x, z), (x, zz), (xx, zz), (xx, z)):
            buf += struct.pack("<3f", a, 0.2, b)
    for i, (*_, flags) in enumerate(polygons):
        buf += struct.pack("<4x4H16xHBB", *range(4 * i, 4 * i + 4), flags, 4, 0)
    struct.pack_into("<II", buf, 96, 1, len(buf) - 104)
    path = tmp_path / "mesh.navmesh"
    path.write_bytes(buf)
    return path


def test_sweep_respects_holes_and_stationary_samples(nav_file):
    mesh = NavMesh(nav_file)
    assert mesh.contains([1, 2])
    assert mesh.contains([2, 2])
    assert not mesh.contains([3, 2])
    assert mesh.first_collision([[1, 2], [1, 2], [5, 2]]) == 2
    assert mesh.first_collision([[3, 2], [5, 2]]) == 0
    assert mesh.first_collision([[1, 2], [1, 2], [1, 1], [5, 1]]) is None
    np.testing.assert_allclose(mesh.snap([2.2, 2]), [2, 2])
    assert mesh.floor_y == pytest.approx(0.2)


def test_shortest_geodesic_and_island(nav_file):
    mesh = NavMesh(nav_file)
    start, goal = [1, 2], [5, 2]
    route = mesh.shortest_path(start, goal)
    assert len(route) == 4 and mesh.first_collision(route) is None
    assert not len(mesh.shortest_path(start, goal, max_length=4.5))
    assert not len(mesh.shortest_path(start, [1, 3], max_length=0.75))
    np.testing.assert_allclose(mesh.shortest_path(start, goal, max_length=4.95), route)
    with pytest.raises(ValueError):
        mesh.shortest_path(start, goal, max_length=-1)
    assert mesh.distance(start, goal) == pytest.approx(2 + 2 * np.sqrt(2))
    assert mesh.distance(start, [1, 3]) == 1
    assert mesh.distance(start, start) == 0
    assert np.isinf(mesh.distance(start, [7.5, 0.5]))
    assert np.isinf(mesh.distance(start, [3, 2]))
    with pytest.raises(ValueError):
        mesh.distance(start, [np.nan, 0])


def test_no_silent_fallback_on_corrupt_mesh(nav_file):
    data = nav_file.read_bytes()
    for broken in (
        data[:50],
        data[:-1],
        b"XXXX" + data[4:],
        data[:208] + struct.pack("<f", 1.0) + data[212:],
    ):
        nav_file.write_bytes(broken)
        with pytest.raises(ValueError):
            NavMesh(nav_file)
