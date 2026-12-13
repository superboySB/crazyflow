"""Clip the four solid native-camera LED bars and their centrelines in 3D."""

import math
from itertools import product

import mujoco
import numpy as np

from zuanfeng import camera, task, vision

SIGNS = np.array(list(product((-1.0, 1.0), repeat=3)))
EDGE_START, EDGE_END = np.where(np.triu((SIGNS[:, None] != SIGNS).sum(-1) == 1, 1))
BAR = ("short_plus", "short_minus", "long_plus", "long_minus")
DIRECTIONS = np.eye(3)[[2, 2, 1, 1]]


def segment_interval(a, b):
    """Given half-space values at two endpoints, find the segment within all planes."""
    d = b - a
    parallel = np.abs(d) < 1e-15
    t = -a / np.where(parallel, 1.0, d)
    lo = np.maximum(0.0, np.max(np.where(d > 1e-15, t, -np.inf), axis=-1))
    hi = np.minimum(1.0, np.min(np.where(d < -1e-15, t, np.inf), axis=-1))
    fail = np.any(parallel & (a < 0.0), axis=-1)
    return np.where(fail, 0.0, np.maximum(0.0, hi - lo))


def any_edge(values):
    """A positive-length edge segment lies inside all of the other solid's planes."""
    return np.any(segment_interval(values[:, EDGE_START], values[:, EDGE_END]) > 0.0, axis=1)


def boxes(vertices, frustum_box):
    """Classify solid bars as outside, intersecting or fully inside the frustum."""
    inside = np.all(vertices >= 0.0, axis=-1)
    full = inside.all(-1)
    possible = ~np.any((vertices < 0.0).all(axis=1), axis=-1)
    seen = inside.any(-1)
    # This also catches the case where only interior portions of a long bar
    # are in the image, and none of the original eight vertices lies inside.
    if np.any(possible & ~seen):
        seen |= any_edge(vertices) | any_edge(frustum_box())
    return seen.astype(int) + full.astype(int)


class Projection:
    """Use the same MuJoCo model, centre-eye pose and clipping planes as camera_frame."""

    def __init__(self, half):
        self.m = camera.camera_model(half)
        self.d = mujoco.MjData(self.m)
        m = self.m
        assert m.ngeom == 4 and m.ncam == 1
        self.cam = m.body("camera").mocapid[0]
        self.gate = m.body("gate").mocapid[0]
        near = m.stat.extent * m.vis.map.znear
        far = m.stat.extent * m.vis.map.zfar
        ty = math.tan(math.radians(m.cam_fovy[0]) / 2)
        tx = ty * vision.WIDTH / vision.HEIGHT
        self.ax = np.array(
            [[0, 0, 1], [0, 0, -1], [1, 0, tx], [-1, 0, tx], [0, 1, ty], [0, -1, ty]]
        ).T
        self.b = np.array([-near, far, 0.0, 0.0, 0.0, 0.0])
        self.frustum = np.column_stack([SIGNS[:, 0] * tx, SIGNS[:, 1] * ty, np.ones(8)]) * np.where(
            SIGNS[:, 2:] > 0, far, near
        )
        self.local = m.geom_size[:, None, :] * SIGNS
        self.ends = (DIRECTIONS * m.geom_size)[:, None, :] * np.array([-1.0, 1.0])[:, None]
        self.length = 2 * (DIRECTIONS * m.geom_size).sum(1)
        self.focus = vision.HEIGHT / (2 * ty)

    def project(self, x, roll):
        d, m = self.d, self.m
        d.mocap_pos[self.cam] = x[:3]
        d.mocap_quat[self.cam] = x[[6, 3, 4, 5]]
        d.mocap_quat[self.gate] = math.cos(roll / 2), math.sin(roll / 2), 0.0, 0.0
        mujoco.mj_forward(m, d)
        # MuJoCo camera looks down -Z. Transform to right, up, positive depth.
        eye = d.cam_xpos[0]
        axes = d.cam_xmat[0].reshape(3, 3) * np.array([1.0, 1.0, -1.0])
        center = (d.geom_xpos - eye) @ axes
        basis = d.geom_xmat.reshape(4, 3, 3).transpose(0, 2, 1) @ axes

        def halfspaces(v):
            return (center[:, None, :] + v @ basis) @ self.ax + self.b

        def inverse():
            local = (self.frustum - center[:, None, :]) @ basis.transpose(0, 2, 1)
            half = m.geom_size[:, None, :]
            return np.concatenate([local + half, half - local], axis=-1)

        status = boxes(halfspaces(self.local), inverse)
        segment = halfspaces(self.ends)
        frac = segment_interval(segment[:, 0], segment[:, 1])
        support = np.abs(d.xmat[m.body("camera").id].reshape(3, 3)[0]) @ np.array(
            [0.07, 0.07, 0.02]
        )
        phase = (
            "approach"
            if x[0] + support < -task.WALL_HALF
            else "cleared"
            if x[0] - support > task.WALL_HALF
            else "overlap"
        )
        return dict(
            camera_to_plane_m=-float(eye[0]),
            phase=phase,
            bar_count=int((status > 0).sum()),
            short_visible=int((status[:2] > 0).sum()),
            full_box_count=int((status == 2).sum()),
            centreline_pct=100 * float(frac @ self.length / self.length.sum()),
            **{f"{k}_status": int(v) for k, v in zip(BAR, status, strict=True)},
            **{f"{k}_pct": 100 * float(v) for k, v in zip(BAR, frac, strict=True)},
        )
