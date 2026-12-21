from types import SimpleNamespace

import numpy as np
import pytest

from scale_nav.clearance import ClearanceSensor, cast
from scale_nav.waypoint_client import approach_stop, braking_band, surface_proxy
from scripts.room_suite import NAMES, commands


def test_approach_requires_consistent_range_angle_and_progress():
    assert approach_stop([1, 0.2], 0.43, 1.2)
    for p, front, moved in [
        ([1, 0.2], 0.56, 1.1),
        ([1, 0.2], 0.33, 0.9),
        ([1, -0.7], 0.32, 1.1),
        ([-1, 0], 0.1, 1.3),
    ]:
        assert not approach_stop(p, front, moved)


def test_distance_encoding():
    d = np.linspace(0, 4, 401, dtype=np.float32)
    for rule in [surface_proxy, braking_band]:
        x = rule(d)
        assert x[0] == 0 and x[-1] == 4 and np.all(np.diff(x) >= 0)
        assert x.dtype == d.dtype and np.all(x >= d)
    np.testing.assert_array_equal(braking_band(d[:15]), d[:15])
    np.testing.assert_allclose(surface_proxy(d[30:99]), d[30:99] + 0.24)


def test_ray_endpoints_and_empty_map():
    edges = np.array([[[1, 0], [1, 2]], [[2, 1], [2, -1]]])
    directions = np.array([[1, 0], [0, 1], [-1, 0]])
    np.testing.assert_allclose(cast(edges, np.zeros(2), directions), [1, 4, 4])
    np.testing.assert_allclose(cast(edges[:0], np.zeros(2), directions), [4, 4, 4])


def test_sensor_pose_hole_slant_and_swept_radius():
    sh = pytest.importorskip("shapely", minversion="2")
    from scale_nav.navmesh import NavMesh
    from scripts.check_clearance import reference

    mesh = NavMesh.__new__(NavMesh)
    mesh.area = sh.box(-2, -3, 2, 1) - sh.box(0.2, -0.3, 0.5, 0.3)
    rig = ClearanceSensor(mesh)
    for yaw in [0, np.pi / 2, -1.73, 2.33]:
        pose = [0.0, 0.0, 0.35, yaw]
        d = rig.sense(pose)
        np.testing.assert_allclose(d.ravel(), reference(mesh, pose), atol=1e-6)
        np.testing.assert_array_equal(d, rig.sense([0, 0, 9, yaw]))
    d = rig.sense([0, 0, 0, 0])
    np.testing.assert_allclose(d.min((1, 2)), [0.2, 1, 2, 3], rtol=0.004)
    assert d[0, 0, 3] > d[0, 3, 3]
    assert mesh.first_collision(np.array([[0.0, 0.0], [0.19, 0.0], [0.6, 0.0]])) is not None
    with pytest.raises(ValueError):
        rig.sense([0, 0, np.nan, 0])


def test_suite_has_equal_experiment_settings(tmp_path):
    for name in NAMES:
        opts = {
            "nav": tmp_path,
            "run": "results",
            "trial": name,
            "port": 20200,
            "shards": 8,
            "trained": False,
        }
        (train,) = commands(SimpleNamespace(**opts, stage="train"))
        assert ("--supervised-only" in train) == name.endswith("-bc")
        assert ("--multirate" in train) == name.startswith("rate")
        (serve,) = commands(SimpleNamespace(**opts, stage="serve"))
        rows = commands(SimpleNamespace(**opts, stage="eval"))
        for key in ("--checkpoints", "--tof-checkpoint"):
            v = serve[serve.index(key) + 1]
            for row in rows[:-1]:
                assert row[row.index(key) + 1] == v
        assert len(rows) == 10 and "--merge" in rows[-2]
        assert rows[0].count("--policy") == 3


def test_near_field_never_hides_an_earlier_surface():
    from scale_nav.clearance import NearFieldSensor

    def sensor(readings):
        return SimpleNamespace(sense=lambda world: np.array(readings, np.float32))

    rig = NearFieldSensor.__new__(NearFieldSensor)
    rig.clearance = sensor([0.15, 0.42, 0.44, 0.11])
    rig.splats = sensor([4, 1, 1, 0.08])
    np.testing.assert_allclose(rig.sense(None), [0.15, 0.42, 1, 0.08])


def test_matched_counts_are_resampled_by_scene():
    from scripts.summarize_room import compute

    keys = [(f"s{i % 45}", f"e{i}") for i in range(157)]
    raw = {
        "pairing": {"tasks": keys},
        "runs": {
            "rate": {"outcomes": "S" * 471, "spl": [0.9] * 471},
            "rate-bc": {"outcomes": "C" * 471, "spl": [0] * 471},
        },
    }
    out = compute(raw)
    b = out["comparisons"]["rate vs rate-bc"]
    assert b["success"]["wins"] == 471 and b["collision"]["losses"] == 471
    assert b["success"]["ci95_pp"] == [100.0, 100.0]
    raw["runs"]["rate"]["outcomes"] = "X" * 471
    with pytest.raises(ValueError):
        compute(raw)
