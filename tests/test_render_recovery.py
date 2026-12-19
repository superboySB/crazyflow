"""Check the 3DGS pose augmentation in the simulator's real body-frame convention."""

from types import SimpleNamespace

import numpy as np

from scale_nav.geometry import habitat_poses, realized, wrap
from scripts.render_recovery import COUNT, sampling, views


def test_offsets_match_se2():
    t = np.linspace(0, 1, 41)
    yaw = 3.10 + 0.3 * t
    ep = SimpleNamespace(
        positions=np.stack((t, 0.0 * t, -2 * t), -1),
        body_positions=np.stack((t, 0.0 * t, -2 * t), -1),
        quats=np.stack([np.cos(yaw * 0.5), t * 0, np.sin(yaw * 0.5), t * 0], axis=-1),
    )
    poses = habitat_poses(ep.body_positions, ep.quats)
    ids, steps = sampling(ep, 25)
    draws = list(views(ep, 25))
    assert len(draws) == COUNT
    np.testing.assert_array_equal(steps[:4], 0.0)
    for (pose, y), i, step in zip(draws, ids, steps, strict=True):
        np.testing.assert_allclose(realized(poses[i], pose), step, atol=1.0e-6)
        np.testing.assert_allclose(y[:2], realized(pose, poses[-1])[:2])
        np.testing.assert_allclose(y[2], wrap(poses[0, 3] - pose[3]))
    np.testing.assert_array_equal(sampling(ep, 25)[1], steps)
    assert not np.allclose(sampling(ep, 23)[1], steps)
