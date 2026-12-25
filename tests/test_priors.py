import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from cinema import priors


@pytest.mark.parametrize("style, frames, pairs", [("orbit", 32, 193), ("approach", 39, 304)])
def test_camera_geometry_and_amp_layout(style: str, frames: int, pairs: int) -> None:
    src = priors.load_motion(style)
    assert len(src.time) == frames
    assert src.metadata["metric_scale"] is False
    assert src.metadata["author_data"] is False
    rel = src.subject_position - src.position
    if style == "orbit":
        np.testing.assert_allclose(np.linalg.norm(rel[:, :2], axis=1).mean(), 1.3)
        assert np.ptp(np.unwrap(np.arctan2(rel[:, 1], rel[:, 0]))) > 2 * np.pi
    else:
        np.testing.assert_allclose(np.linalg.norm(rel[-1]), 1)
        np.testing.assert_allclose(src.quaternion[0], [0, 0, 0, 1], atol=1e-6)
        assert np.linalg.norm(rel[0]) > 1.9

    motion = priors.fit_dmp(src)
    data = priors.transitions(motion)
    assert data.dtype == np.float32 and data.shape == (8 * pairs, 48)
    np.testing.assert_array_equal(data[: pairs - 1, 24:], data[1:pairs, :24])
    np.testing.assert_allclose(data[:pairs, 6:12], data[pairs : 2 * pairs, 6:12])
    # A 90° yaw rotates the subject history in world coordinates.
    np.testing.assert_allclose(data[2 * pairs, 12:15], data[0, [13, 12, 14]] * [-1, 1, 1])
    rel = motion.subject_position - motion.position
    np.testing.assert_allclose(data[0, 12:24], np.tile(rel[0], 4))
    np.testing.assert_allclose(data[3, 12:24], rel[3::-1].ravel())
    rot = Rotation.from_quat(motion.quaternion[3])
    np.testing.assert_allclose(data[3, :6], rot.as_matrix()[:2].ravel())
    v = (motion.position[4] - motion.position[2]) / 0.04
    np.testing.assert_allclose(data[3, 6:9], rot.inv().apply(v))


@pytest.mark.parametrize("style, axis, sign", [("powerloop", 1, -1), ("corkscrew", 0, 1)])
def test_complete_turn_survives_dmp(style: str, axis: int, sign: int) -> None:
    motion = priors.fit_dmp(priors.load_motion(style))
    assert motion.metadata["provenance"] == "synthetic_geometry"
    body_up = Rotation.from_quat(motion.quaternion).as_matrix()[:, 2, 2]
    assert body_up[0] > 0.99 and body_up.min() < -0.99 and body_up[-1] > 0.99
    assert motion.quaternion[0] @ motion.quaternion[-1] < -0.99
    feature = priors.expert_pairs(style, yaw_copies=1)
    np.testing.assert_allclose(feature[:, 9 + axis], sign * np.pi, atol=0.01)


def test_import_scaling_and_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    t = np.linspace(0, 2, 21)
    q = np.broadcast_to([0.0, 0, 0, 1], (len(t), 4)).copy()
    q[::2] *= -1
    path = tmp_path / "input.npz"
    position = np.column_stack((t, 2 * t, 0 * t))
    fields = dict(
        time=t + 1,
        quaternion=q,
        position=position,
        meta_json=json.dumps(dict(style="approach", provenance="unit_test")),
    )
    np.savez(path, **fields)
    with pytest.raises(ValueError, match="subject_position"):
        priors.load_motion("approach", path)
    np.savez(path, subject_position=position + 1, **fields)
    with pytest.raises(ValueError, match="style"):
        priors.load_motion("orbit", path)
    args = [
        "priors",
        "--style",
        "approach",
        "--source",
        str(path),
        "--output",
        str(tmp_path),
        "--temporal-scale",
        "0.5",
        "--spatial-scale",
        "3",
        "--yaw-copies",
        "1",
    ]
    monkeypatch.setattr(sys, "argv", args)
    priors.main()
    with np.load(tmp_path / "approach.npz", allow_pickle=False) as archive:
        pairs = archive["pairs"]
        assert pairs.shape == (50, 48)
        np.testing.assert_allclose(pairs[:, 6], 6, atol=1e-4)
        np.testing.assert_allclose(pairs[:, 7], 12, atol=1e-4)
        np.testing.assert_allclose(pairs[:, 9:12], 0, atol=1e-6)
        np.testing.assert_allclose(pairs[:, 12:24], 3, atol=1e-4)
        assert json.loads(archive["meta_json"].item())["provenance"] == "unit_test"


@pytest.mark.parametrize("field", ["quaternion", "time", "position", "subject_position"])
def test_invalid_pose_samples(tmp_path: Path, field: str) -> None:
    src = priors.load_motion("orbit")
    data = src._asdict()
    data["meta_json"] = json.dumps(data.pop("metadata"))
    data[field] = np.array(data[field])
    data[field][1] = 0 if field in ("quaternion", "time") else np.nan
    path = tmp_path / "invalid.npz"
    np.savez(path, **data)
    with pytest.raises(ValueError):
        priors.expert_pairs("orbit", path)
