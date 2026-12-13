"""Run the native RGB renderer with a centered, fixed-pitch sensor ROI."""
import argparse
import hashlib
from pathlib import Path
import time

import jax
import numpy as np
from zuanfeng import camera, deploy, physics, task, vision

from experiments.gap.run import scene

ORIGINAL = Path("assets/comparison.npz")
FOV87 = 87  # a horizontal angle, distinct from the 4:3 width codes below
WIDTHS = (80, 40, 32, 24, FOV87)
STATIC = ("wide", "raw", "old")
MODES = STATIC + ("b", "v", "h", "vh", "f", "vf", "nof", "ctrl")
SPECIALIST = Path("experiments/gap/followup/evidence/specialist.npz")


def angular_bounds(size, degrees):
    ray = (np.arange(size) - 0.5 * (size - 1)) / vision.FOCAL
    keep = np.flatnonzero(np.abs(ray) <= np.tan(np.deg2rad(degrees * 0.5)))
    return slice(int(keep[0]), int(keep[-1]) + 1)


CROP87 = (angular_bounds(480, 58), angular_bounds(640, 87))
assert CROP87 == (slice(138, 342), slice(145, 495))


def bounds(width):
    if width == FOV87:
        return CROP87
    if width not in WIDTHS:
        raise ValueError("Invalid camera width")
    return slice(240 - width * 3, 240 + width * 3), slice(320 - width * 4, 320 + width * 4)


def sensor(image, width):
    """Return only the physical detector area, detached from the full render."""
    if image.shape != (480, 640, 3) or image.dtype != np.uint8:
        raise ValueError("Expected a 480 x 640 uint8 RGB render")
    return image[bounds(width)].copy()


def measure(roi, roll, pitch):
    """Use original intrinsics. Only this ROI and the attitude are available."""
    if roi.shape == (204, 350, 3):
        width = FOV87
    else:
        width = roi.shape[1] // 8
        if width == FOV87 or roi.shape != (6 * width, 8 * width, 3):
            raise ValueError("Unexpected ROI")
    if roi.dtype != np.uint8:
        raise ValueError("Expected RGB uint8")
    blue = roi[..., 2]
    edge = max(blue[:8].max(), blue[-8:].max(), blue[:, :8].max(), blue[:, -8:].max())
    peak = blue.max()
    canvas = np.zeros((480, 640, 3), np.uint8)
    canvas[bounds(width)] = roi
    q = deploy.encode(canvas, np.array([roll, pitch], np.float32))
    return q, edge, peak


class Reference:
    """Unmodified actor-3 GRU readout for a baseline independent of the corrector."""

    def __init__(self):
        self.actor = deploy.experts(deploy._load(ORIGINAL))[3]

    def reset(self):
        self.h = np.zeros_like(self.actor["hidden_b"])
        self.prev = deploy._NEUTRAL.copy()

    def step(self, q, roll, pitch, gate):
        angles = np.asarray([roll, pitch], np.float32)
        obs = np.concatenate((q, 3 * angles, 3 * (self.prev - deploy._NEUTRAL)))
        self.prev, self.h = deploy._gru(self.actor, obs, self.h)
        return self.prev.copy()


class Stream:
    rate = False
    control = "attitude80"

    def __init__(self, mode, width, path, reference=False, capture=False):
        self.capture = capture
        self.width = 80 if mode == "wide" else width
        if reference:
            if mode not in ("wide", "raw"):
                raise ValueError("Reference is an uncorrected actor")
            self.net = Reference()
        else:
            from experiments.gap.fov.infer import Controller

            self.net = Controller("raw" if mode == "wide" else mode, path)

    def reset(self):
        self.net.reset()
        self.rows = []
        self.frames = []

    def predict(self, rgb, roll, pitch):
        roi = sensor(rgb, self.width)
        q, edge, peak = measure(roi, roll, pitch)
        gate = bool(edge > 0.1 * 255 or peak <= 0.03 * 255)
        if not self.rows:
            self.first = hashlib.sha256(roi.tobytes()).hexdigest()
            self.q0 = q.copy()
        self.rows.append((edge, peak))
        command = self.net.step(q, roll, pitch, gate)
        if np.shape(command) != (4,) or not np.isfinite(command).all():
            raise ValueError("Expected a finite four-command vector")
        if self.capture:
            # Save the rendered image after the command has been issued, for diagnosis only.
            self.frames.append((rgb.copy(), q.copy(), [roll, pitch], command.copy()))
        return command


def jobs(args):
    for mode in args.modes:
        for seed in ([0] if mode in STATIC else args.seeds):
            path = None if mode in STATIC else args.weights / f"seed{seed}-{mode}.npz"
            for width in ([80] if mode == "wide" else args.widths):
                for key in range(args.base, args.base + args.count):
                    yield mode, width, seed, path, key


def run(args, mode, width, seed, path, key):
    file = args.out / f"w{width}-{mode}-{seed}-{key}.npz"
    if file.exists():
        raise FileExistsError(file)
    start = time.monotonic()
    s = scene(jax.random.key(key), args.batch, False)
    save = args.record and (mode, width, key) == ("raw", args.widths[0], args.base)
    streams = [Stream(mode, width, path, args.reference, save and i == 0) for i in range(args.batch)]
    ticks = camera.fly(streams, s)["ticks"]
    marks = {k: np.asarray(v) for k, v in task.assess(ticks, s).items()}
    hit, _ = task.geometry(ticks.reshape(-1, args.batch, ticks.shape[-1]), s.roll, s.half)
    overlap = np.asarray(hit)
    marks["first_overlap"] = np.where(overlap.any(0), overlap.argmax(0) + 1, -1)
    if save:
        rgb, q, angles, actions = map(np.stack, zip(*streams[0].frames, strict=True))
        with (args.out / "example.npz").open("xb") as f:
            np.savez_compressed(
                f, key=key, index=0, width=width, mode=mode,
                rgb=rgb, roi=np.stack([sensor(frame, width) for frame in rgb]),
                q=q, angles=angles, actions=actions, trace=np.asarray(streams[0].rows),
                time_s=np.arange(task.N) * physics.DT, first_overlap=marks["first_overlap"][0],
                initial=np.asarray(s.initial[0]), tilt=np.asarray(s.roll[0]),
                success=marks["success"][0], margin=marks["margin"][0],
            )
    trace = np.asarray([a.rows for a in streams], dtype=np.uint8)
    assert trace.shape == (args.batch, task.N, 2)
    edge = trace[..., 0] > 0.1 * 255
    dark = trace[..., 1] <= 0.03 * 255
    actor = ORIGINAL if args.reference else SPECIALIST
    sha = hashlib.sha256((path or actor).read_bytes()).hexdigest()
    with file.open("xb") as fp:
        np.savez_compressed(
            fp, seed=seed, key=key, width=width, mode=mode, sha256=sha, reference=args.reference,
            initial=np.asarray(s.initial), roll=np.asarray(s.roll), trace=trace,
            first=np.asarray([a.first for a in streams]), q0=np.stack([a.q0 for a in streams]),
            **marks,
        )
    print(file, "success", int(marks["success"].sum()), "edge", edge.sum(), "dark", dark.sum(),
          "gate0", (edge | dark)[:, 0].sum(), "s", round(time.monotonic() - start, 2), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--weights", type=Path, default=Path("experiments/gap/fov/weights"))
    ap.add_argument("--modes", nargs="+", choices=MODES, required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[])
    ap.add_argument("--widths", nargs="+", type=int, choices=WIDTHS, default=[40])
    ap.add_argument("--base", type=int, default=660013)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--count", type=int, default=4)
    ap.add_argument("--reference", action="store_true")
    ap.add_argument("--record", action="store_true", help="Save the first raw flight at the first width")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    if not 0 <= args.shard < args.workers:
        ap.error("Invalid worker index")
    if not args.seeds and set(args.modes) - set(STATIC):
        ap.error("Supply --seeds for learned correction modes")
    for items in (args.modes, args.seeds, args.widths):
        if len(items) != len(set(items)):
            ap.error("Repeated mode, width or seed")
    if min(args.batch, args.count) < 1:
        ap.error("Invalid batch or count")
    if jax.default_backend() != "cpu":
        ap.error("Use the CPU for native confirmation")
    args.out.mkdir(parents=True, exist_ok=True)
    for i, job in enumerate(jobs(args)):
        if i % args.workers == args.shard:
            run(args, *job)


if __name__ == "__main__":
    main()
