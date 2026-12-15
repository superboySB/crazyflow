"""Frames shared by replay, state control and evaluation.

Pose = Crazyflow (x, y, z, yaw) in metres and radians. The policy command is
forward, right and clockwise yaw in the current horizontal heading frame.
"""

from __future__ import annotations

import numpy as np

from .data import habitat_yaw

H_TO_CF = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def habitat_poses(positions, quats):
    """Map Habitat Y-up positions and WXYZ camera rotations to Z-up poses."""
    yaw = habitat_yaw(quats)
    xyz = np.asarray(positions) @ H_TO_CF.T
    return np.concatenate((xyz, wrap(yaw + np.pi / 2)[..., None]), axis=-1)


def to_habitat(pose):
    pose = np.asarray(pose)
    return pose[..., :3] @ H_TO_CF, wrap(pose[..., 3] - np.pi / 2)


def heading(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, s], [s, -c]])


def advance(pose, action):
    target = np.array(pose, dtype=float)
    target[:2] += heading(pose[3]) @ action[:2]
    target[3] = wrap(pose[3] - action[2])
    return target


def realized(start, end):
    local = heading(start[3]) @ (end[:2] - start[:2])
    return np.array([*local, wrap(start[3] - end[3])])


def camera_at(pose, reference, quat_wxyz, offset):
    """Stabilized camera, preserving initial pitch/roll relative to yaw.

    Rotate the *full* initial optical frame about world up, and translate
    along horizontal heading. Output is Habitat position and OpenGL c2w.
    """
    from scipy.spatial.transform import Rotation

    xyz, _ = to_habitat(pose)
    xyz += H_TO_CF.T @ np.array([*heading(pose[3])[:, 0], 0.0]) * offset
    base = Rotation.from_quat(np.roll(quat_wxyz, -1)).as_matrix()
    delta = Rotation.from_euler("y", pose[3] - reference[3]).as_matrix()
    return xyz, delta @ base


def demo_camera(pose, reference, quat_wxyz, offset, legacy):
    """Recover the demonstration camera from a body pose and the reset quaternion.

    The released poses imply two different fixed rotation axes. For legacy
    rerenders R(t) = R(0) Ry(b), while the other trajectories follow
    Rx(pitch) Ry(b) Rz(roll). The projected heading is not generally b.
    No future quaternion or reference position is needed during a rollout.
    """
    from scipy.spatial.transform import Rotation

    xyz, yaw = to_habitat(pose)
    arm = offset * (2 if legacy else 1)
    xyz += arm * np.array([-np.sin(yaw), 0.0, -np.cos(yaw)])
    base = Rotation.from_quat(quat_wxyz, scalar_first=True).as_matrix()
    if legacy:
        basis = base
    else:
        # The last column is [sin b, -sin pitch cos b, cos pitch cos b].
        # Choose the small pitch solution, including when cos b is negative.
        if np.hypot(base[1, 2], base[2, 2]) < 1e-7:
            raise ValueError("An initial view exactly along X cannot identify the pitch")
        pitch = np.arctan2(-base[1, 2], base[2, 2])
        pitch = (pitch + np.pi / 2) % np.pi - np.pi / 2
        basis = Rotation.from_euler("x", pitch).as_matrix()
    # Undo the horizontal projection of basis @ [sin b, 0, cos b].
    headings = np.array([reference[3] - np.pi / 2, yaw])
    rays = np.stack((np.sin(headings), np.cos(headings)))
    sine, cosine = np.linalg.solve(basis[::2, ::2], rays)
    start, current = np.arctan2(sine, cosine)
    delta = Rotation.from_euler("y", current - start).as_matrix()
    return xyz, basis @ delta @ basis.T @ base


def benchmark_camera(pose, pitch_deg, offset, start_quat=None):
    """Match the ScaleNav evaluator's Habitat sensor at reset and after motion.

    Pass the recorded WXYZ quaternion only at reset. The official step uses
    Rx(-pitch) @ Ry(yaw), with a pitch-compensated sensor offset in agent axes.
    """
    from scipy.spatial.transform import Rotation

    xyz, yaw = to_habitat(pose)
    pitch = np.deg2rad(pitch_deg)
    if start_quat is None:
        rotation = Rotation.from_euler("x", -pitch) * Rotation.from_euler("y", yaw)
    else:
        rotation = Rotation.from_quat(start_quat, scalar_first=True)
    local = offset * np.array([0.0, np.sin(pitch), -np.cos(pitch)])
    return xyz + rotation.apply(local), rotation.as_matrix()


def focal_length(width, hfov):
    if not 0 < hfov < 180:
        raise ValueError("Horizontal FOV must be in (0, 180) degrees")
    return width / (2 * np.tan(np.deg2rad(hfov) / 2))


def vertical_fov(width, height, hfov):
    return np.rad2deg(2 * np.arctan(height / (2 * focal_length(width, hfov))))
