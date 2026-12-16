"""CPU checks for synthetic fixed-image targets and the service-facing manifest."""

import hashlib
import json
from itertools import product

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from scripts.render_image_goals import box_in_frustum, goal_camera, publish, write_image


@pytest.mark.parametrize("dx,dz", [(0, -1), (0, 1), (1, 0), (-1, 0), (3, -4), (-4, 3)])
def test_endpoint_heading_and_sensor(dx, dz):
    task = {
        "start_xyz": [5, 0.2, -2],
        "goal_xyz": [5 + dx, 0.2, -2 + dz],
        "cam_height_m": 0.352846,
        "cam_forward_m": 0.35,
        "cam_pitch_deg": 1.066,
    }
    center, rot = goal_camera(task)
    # Independently reconstruct the release's _yaw_pitch_to_quat_wxyz.
    yaw = np.arctan2(-dx, -dz)
    pitch = np.deg2rad(1.066)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    ref = Rotation.from_quat([-sp * cy, cp * sy, -sp * sy, cp * cy])
    body = np.array([5 + dx, 0.552846, -2 + dz])
    np.testing.assert_allclose(rot, ref.as_matrix(), atol=1e-12)
    np.testing.assert_allclose(
        center, body + ref.apply([0, 0.35 * np.sin(pitch), -0.35 * np.cos(pitch)]), atol=1e-12
    )
    ray = -rot[::2, 2]
    assert np.dot(ray, [dx, dz]) / (np.linalg.norm(ray) * np.hypot(dx, dz)) > 0.99999999


def test_frustum_intersection():
    # The center of this large wall is in view. Its eight corners are outside.
    wall = np.array(list(product([-9, 9], [-9, 9], [-4, -3])))
    assert box_in_frustum(wall, np.zeros(3), np.eye(3), 70)
    assert not box_in_frustum(-wall, np.zeros(3), np.eye(3), 70)
    assert not box_in_frustum(wall + [30, 0, 0], np.zeros(3), np.eye(3), 70)


def test_manifest_hash_and_contract(tmp_path):
    from scripts.render_image_goals import PROTOCOL

    (tmp_path / "images").mkdir()
    task = {"scene_id": "room", "episode_id": "episode"}
    image = np.full((288, 512, 3), 80, dtype=np.uint8)
    row = write_image(tmp_path, task, image)
    path = tmp_path / row["file"]
    assert row["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    np.testing.assert_array_equal(np.load(path, allow_pickle=False), image)
    info = {"scene": "room", "episode": "episode", "path_m": 3.5}
    (tmp_path / "shard-0.json").write_text(
        json.dumps({"protocol": PROTOCOL, "rows": [row], "audit": [info]})
    )
    publish(tmp_path, [task], 1)
    data = json.loads((tmp_path / "manifest.json").read_text())
    assert set(data["rows"][0]) == {"scene", "episode", "file", "sha256"}
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="SHA-256"):
        publish(tmp_path, [task], 1)
