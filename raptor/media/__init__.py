"""Read synchronous Crazyflow traces and calculate score-window statistics."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

FPS = 25


@dataclass(frozen=True)
class Trace:
    """One condition, with method-major histories on a uniform sample grid."""

    name: str
    title: str
    methods: list[str]
    time: np.ndarray
    target: np.ndarray
    pos: np.ndarray
    quat: np.ndarray
    rpm: np.ndarray
    cmd: np.ndarray
    tv: np.ndarray
    valid: np.ndarray
    score: np.ndarray
    rpm_max: float
    method_targets: np.ndarray | None = None

    @property
    def targets(self) -> np.ndarray:
        """Preserve sub-micrometre reference differences between SITL and batch evaluation."""
        if self.method_targets is not None:
            return self.method_targets
        return np.broadcast_to(self.target, self.pos.shape)

    @property
    def stops(self) -> np.ndarray:
        """First frame of each terminal invalid suffix, or one past the score window."""
        return np.where(self.valid[:, : self.end + 1], np.arange(self.end + 1) + 1, 0).max(axis=1)

    @property
    def dt(self) -> float:
        """Sampling period in seconds."""
        return float((self.time[-1] - self.time[0]) / (len(self.time) - 1))

    @property
    def start(self) -> int:
        """Index of the first scored sample."""
        return int(np.flatnonzero(self.score)[0])

    @property
    def end(self) -> int:
        """Index of the last scored sample, inclusive."""
        return int(np.flatnonzero(self.score)[-1])

    def validate(self) -> None:
        """Check aligned grids, physical units and finite values on valid frames."""
        m, t = len(self.methods), len(self.time)
        if m < 1 or t < 2 or len(set(self.methods)) != m:
            raise ValueError("Expected distinct methods and at least two time samples")
        if self.dt <= 0 or not np.allclose(np.diff(self.time), self.dt, atol=3e-6, rtol=1e-4):
            raise ValueError("Expected a uniform, strictly increasing clock")
        if self.valid.shape != (m, t) or self.score.shape != (t,) or not self.score.any():
            raise ValueError("Invalid time masks")
        if not self.score[self.start : self.end + 1].all():
            raise ValueError("Expected one contiguous score window")
        if self.target.shape != (t, 3) or not np.isfinite(self.target).all():
            raise ValueError("Invalid reference positions")
        if self.targets.shape != (m, t, 3) or not np.allclose(
            self.targets, self.target, rtol=0, atol=2e-6
        ):
            raise ValueError("Inconsistent per-method references")
        if not np.isfinite(self.rpm_max) or self.rpm_max <= 0:
            raise ValueError("Invalid RPM limit")
        if self.tv.shape != (m, t) or not np.isfinite(self.tv).all():
            raise ValueError("Expected cumulative command variation after each sample interval")
        if (self.tv < 0).any() or (np.diff(self.tv) < 0).any():
            raise ValueError("Cumulative command variation cannot decrease")
        if self.tv[:, : self.start].any():
            raise ValueError("Command variation must accumulate from the score start")
        for values, width in ((self.pos, 3), (self.quat, 4), (self.rpm, 4), (self.cmd, 4)):
            if values.shape != (m, t, width) or not np.isfinite(values[self.valid]).all():
                raise ValueError("Missing or non-finite flight data on a valid sample")
        if not np.allclose(np.linalg.norm(self.quat[self.valid], axis=-1), 1, atol=0.002):
            raise ValueError("Expected unit quaternions in xyzw order")

    def metrics(self) -> np.ndarray:
        """Cumulative 3D and Z RMSE in cm and mean absolute command rate in 1/s."""
        use = self.valid & self.score
        delta = np.where(use[..., None], self.pos - self.targets, 0.0) * 100
        count = use.cumsum(axis=1)
        # Accumulated over every physics tick in each 10 ms bin, including held commands.
        # Differencing cmd_rpm at the recording rate would alias the 500 Hz inner loop.
        intervals = np.maximum(1, self.score.cumsum())
        tv = self.tv / (intervals * self.dt)
        rms = np.sqrt((delta**2).sum(-1).cumsum(axis=1) / np.maximum(1, count))
        z = np.sqrt((delta[..., 2] ** 2).cumsum(axis=1) / np.maximum(1, count))
        available = (count > 0) & (np.arange(len(self.time)) < self.stops[:, None])
        return np.stack(
            [
                np.where(available, rms, np.nan),
                np.where(available, z, np.nan),
                np.where(use & (count == intervals), tv, np.nan),
            ],
            axis=-1,
        )

    def phases(self) -> np.ndarray:
        """Approximate signed propeller phase from the mechanical RPM stream."""
        steps = (self.rpm[:, :-1] + self.rpm[:, 1:]) * 0.5
        steps = np.where((self.valid[:, :-1] & self.valid[:, 1:])[..., None], steps, 0.0)
        angles = steps * np.diff(self.time)[None, :, None] * (2 * np.pi / 60)
        phases = np.pad(angles.cumsum(1), ((0, 0), (1, 0), (0, 0)))
        return (phases * [1, -1, 1, -1]) % (2 * np.pi)

    def frames(self, warmup: bool = False) -> np.ndarray:
        """Last recorded sample in each 25 Hz bin, including the last scored sample."""
        first = 0 if warmup else self.start
        length = self.end - first + 1
        bins = length * self.dt * FPS
        n = max(1, int(round(bins)) if abs(bins - round(bins)) < 0.01 else int(np.ceil(bins)))
        ids = np.floor(np.arange(1, n + 1) / (FPS * self.dt) + 0.01).astype(int) - 1
        ids[-1] = length - 1
        return first + ids.clip(0, length - 1)


def load(path: Path) -> list[Trace]:
    """Load the flight records without allowing pickled Python objects."""
    with np.load(path, allow_pickle=False) as data:
        names = data["names"].astype(str).tolist()
        titles = data["titles"].astype(str).tolist()
        methods = data["methods"].astype(str).tolist()
        clock = data["time"].astype(float)
        if not names or len(names) != len(set(names)):
            raise ValueError("Condition identifiers must be unique")
        count, length = len(names), len(clock)
        limits = np.broadcast_to(data["rpm_max"], (count,))
        target = np.broadcast_to(data["target"].astype(float), (count, length, 3))
        score = np.broadcast_to(data["score"].astype(bool), (count, length))
        histories = [data[k].astype(float) for k in ("pos", "quat", "rpm", "cmd_rpm", "tv_acc")]
        masks = data["valid"].astype(bool)
    traces = []
    for i, name in enumerate(names):
        trace = Trace(
            name,
            titles[i],
            methods,
            clock,
            target[i],
            *(arr[i] for arr in histories),
            masks[i],
            score[i],
            float(limits[i]),
        )
        trace.validate()
        traces.append(trace)
    return traces
