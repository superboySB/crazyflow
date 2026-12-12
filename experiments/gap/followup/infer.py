"""Standalone NumPy inference for the 65–70 degree specialist and the 80x60 simulator.

One call per 40 ms. Pass None on a missing frame. Call reset() for each flight.
"""

import argparse
from pathlib import Path

import numpy as np

NEUTRAL = np.array([0.0, 0.0, 0.0, 0.5491380095481873], dtype=np.float32)
SCALE = np.array([np.deg2rad(80), np.deg2rad(80), np.pi / 1.5, 0.5], dtype=np.float32)
OFFSET = np.array([0.0, 0.0, 0.0, 0.5], dtype=np.float32)


def moments(rgb):
    """Eight measurements from a calibrated 60 x 80 x 3 analytic camera frame."""
    rgb = np.asarray(rgb, dtype=np.float32)
    if rgb.shape != (60, 80, 3) or not (
        np.isfinite(rgb).all() and rgb.min() >= 0 and rgb.max() <= 1
    ):
        raise ValueError("Expected 60 x 80 RGB, float in [0,1]")
    f = np.float32(40 / np.tan(np.pi / 3))
    y = (39.5 - np.arange(80, dtype=np.float32))[None] / f
    z = (29.5 - np.arange(60, dtype=np.float32))[:, None] / f
    w = np.maximum(0.45 * rgb[:, :, 1] + 0.55 * rgb[:, :, 2] - 0.5 * rgb[:, :, 0] - 0.015, 0.0)
    mass = w.sum()
    inv = 1.0 / np.maximum(mass, 0.01)

    def avg(v):
        return np.sum(w * v) * inv

    cy, cz = avg(y), avg(z)
    yy = avg(y * y) - cy**2 - (0.59 / f) ** 2
    zz = avg(z * z) - cz**2 - (0.59 / f) ** 2
    yz = avg(y * z) - cy * cz
    trace = np.maximum(yy + zz, 0.0005)
    r = 1.51 * np.sqrt(trace)
    border = (np.abs(y) > 39 / f) | (np.abs(z) > 29 / f)
    return np.array(
        [
            3 * cy,
            3 * cz,
            np.clip(cy / r, -4.0, 4.0),
            np.clip(cz / r, -4.0, 4.0),
            4 * r,
            0.91 * (yy - zz) / trace,
            1.82 * yz / trace,
            np.maximum(1 - 5 * avg(border), 0),
        ],
        dtype=np.float32,
    ) * np.float32(np.minimum(1.0, mass / 4))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -80, 80)))


def elu(x):
    return np.maximum(x, 0.0) + np.expm1(np.minimum(x, 0.0))


class Specialist:
    """Each flight owns a separate recurrent state. No JAX or Crazyflow import."""

    def __init__(self, checkpoint):
        with np.load(checkpoint, allow_pickle=False) as data:
            self.params = dict(data)
        self.reset()

    def reset(self):
        self.h = np.zeros(96, np.float32)
        self.prev = None
        self.older = None
        self.last = NEUTRAL.copy()

    def predict(self, rgb, roll, pitch, previous_command=None):
        """Return roll, pitch (rad), yaw rate (rad/s) and thrust fraction."""
        return self.predict_moments(
            None if rgb is None else moments(rgb), roll, pitch, previous_command
        )

    def predict_moments(self, frame, roll, pitch, previous_command=None):
        p = self.params
        last = self.last if previous_command is None else np.asarray(previous_command, np.float32)
        angles = np.asarray([roll, pitch], np.float32)
        if last.shape != (4,) or angles.shape != (2,) or not np.isfinite(np.r_[angles, last]).all():
            raise ValueError("Expected two angles in radians and the last four issued commands")
        side = np.r_[angles * 3, (last - NEUTRAL) * 3]
        if frame is None:
            if self.prev is None:
                raise ValueError("A valid first frame is required")
            prev = self.prev[:8]
            x = np.r_[
                self.h, prev, prev - self.older[:8], side[:2], side[:2] - self.prev[8:10], side[2:]
            ]
            x = (x - p["mean"]) / p["scale"]
            for i in range(3):
                x = np.einsum("i,ij->j", x, p[f"w{i}"]) + p[f"b{i}"]
                if i < 2:
                    x *= sigmoid(x)
            frame = prev + x
        frame = np.asarray(frame, np.float32)
        if frame.shape != (8,) or not np.isfinite(frame).all():
            raise ValueError("Need 8 finite moments, or None for missing")
        obs = np.r_[frame, side]

        def linear(x, name):
            return np.einsum("i,ij->j", x, p[name + "_w"]) + p[name + "_b"]

        r, z, n = np.split(linear(linear(obs, "embed"), "gru"), 3)
        rr, rz, rn = np.split(linear(self.h, "recurrent"), 3)
        keep = sigmoid(z + rz)
        h = keep * self.h + (1.0 - keep) * np.tanh(n + sigmoid(r + rr) * rn)
        fused = np.r_[elu(linear(h, "hidden")), side]
        u = OFFSET + SCALE * np.tanh(linear(elu(linear(fused, "fuse")), "acro"))
        if not np.isfinite(np.r_[h, u]).all():
            raise FloatingPointError("Nonfinite controller output")
        self.older = obs if self.prev is None else self.prev
        self.prev, self.last, self.h = obs, u.copy(), h
        return u


def main():
    root = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, default=root / "evidence/specialist.npz")
    ap.add_argument("--frames", type=Path, default=root / "evidence/example.npz")
    args = ap.parse_args()
    actor = Specialist(args.checkpoint)
    with np.load(args.frames, allow_pickle=False) as f:
        for i, (rgb, valid, rp) in enumerate(zip(f["rgb"], f["valid"], f["angles"], strict=True)):
            command = actor.predict(rgb if valid else None, *rp)
            print(i, "camera" if valid else "missing", *command.tolist())


if __name__ == "__main__":
    main()
