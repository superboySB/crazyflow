"""Synthetic camera and onboard estimation errors for Aer-JEPA.

At level 1 a camera has a fixed exposure factor in [0.8, 1.2], independent
channel gains in [0.9, 1.1] and a black-level offset in [-8, 8]. These draws
are uniform. Each pixel and channel also gets fresh Gaussian noise with
standard deviation 6 on the 0..255 scale (5 in the original noise test).

The first ten sensor channels retain the original per-tick Gaussian noise.
Each gets an independent fixed uniform bias of plus or minus three standard
deviations. The resulting RMS error doubles. In physical units the bias
limits are 0.09 m/s per velocity axis, 0.06 m altitude, 0.015 rad per Euler
angle and 0.06 rad/s per body rate. Perturbations act after conversion to
heading-relative observations. Previous controls stay exact. These synthetic
ranges are stress tests, not measurements from a specific airframe.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor


def _calibration(
    count: int, device: torch.device, level: float, rng: torch.Generator | None
) -> tuple[Tensor, Tensor, Tensor]:
    if not math.isfinite(level) or level < 0:
        raise ValueError("Expected a finite nonnegative perturbation level")
    # One set of static offsets per room or training window.
    draws = torch.rand((count, 1, 15), dtype=torch.float32, device=device, generator=rng)
    draws = draws.mul_(2).sub_(1).mul_(level)
    exposure = (1 + 0.2 * draws[..., :1]).clamp_min_(0)
    white_balance = (1 + 0.1 * draws[..., 1:4]).clamp_min_(0)
    gain = (exposure * white_balance)[..., None, None]
    black = (8 * draws[..., 4:5])[..., None, None]
    bias = 3 * draws[..., 5:]
    return gain, black, bias


def _apply(
    rgb: Tensor,
    obs: Tensor,
    calibration: tuple[Tensor, Tensor, Tensor],
    level: float,
    rng: torch.Generator | None,
) -> tuple[Tensor, Tensor]:
    # Axis 1 indexes either the two commands for the same room (evaluation)
    # or distinct instants of a training window. Share noise only in the former.
    gain, black, bias = calibration
    n, t, channels, h, w = rgb.shape
    ticks = 1 if rng is not None else t
    pixel = torch.randn(
        (n, ticks, channels, h, w), dtype=torch.float32, device=rgb.device, generator=rng
    )
    frame = rgb.float().mul_(gain).add_(black).add_(pixel, alpha=6 * level)
    frame = frame.round_().clamp_(0, 255).byte()

    error = torch.randn((n, ticks, 10), dtype=torch.float32, device=obs.device, generator=rng)
    error.mul_(level).add_(bias)
    # Scales match aer.task.sensors. Scalar operations avoid host-to-device
    # constant tensor copies when capturing the training step in a CUDA graph.
    error[..., :2].mul_(0.03)
    error[..., 2].mul_(0.09)
    error[..., 3].mul_(0.06)
    error[..., 4:6].mul_(0.025)
    error[..., 6].mul_(0.01)
    error[..., 7:].mul_(0.02)
    return frame, torch.cat((obs[..., :10] + error, obs[..., 10:]), dim=-1)


def _check(rgb: Tensor, obs: Tensor, ndim: int) -> None:
    if rgb.ndim != ndim or rgb.shape[-3] != 3 or rgb.dtype != torch.uint8:
        raise ValueError("Expected uint8 camera frames with three channels")
    if obs.shape != (*rgb.shape[:-3], 14) or obs.dtype != torch.float32 or obs.device != rgb.device:
        raise ValueError("Expected matching float32 onboard observations with 14 channels")


class Perturbation:
    """Create once per evaluation rollout, keeping each adjacent red/blue pair matched."""

    def __init__(
        self, count: int, device: torch.device, seed: int = 9214, level: float = 1.0
    ) -> None:
        """Use a private device RNG so unrelated sampling cannot change the rollout."""
        if count < 2 or count % 2:
            raise ValueError("Expected a positive even batch of paired commands")
        self.count = count
        self.level = level
        self.rng = torch.Generator(device=device).manual_seed(seed)
        self.calibration = _calibration(count // 2, device, level, self.rng)

    def __call__(self, rgb: Tensor, onboard: Tensor) -> tuple[Tensor, Tensor]:
        """Perturb one tick [B,3,H,W] and [B,14] without changing the input buffers."""
        _check(rgb, onboard, 4)
        if len(rgb) != self.count or rgb.device != self.calibration[0].device:
            raise ValueError("Keep the same batch size and device throughout the rollout")
        if self.level == 0:
            return rgb, onboard
        pairs = (self.count // 2, 2)
        frame, obs = _apply(
            rgb.unflatten(0, pairs),
            onboard.unflatten(0, pairs),
            self.calibration,
            self.level,
            self.rng,
        )
        return frame.flatten(0, 1), obs.flatten(0, 1)


def augment(rgb: Tensor, obs: Tensor, level: float) -> tuple[Tensor, Tensor]:
    """Perturb [B,T,3,H,W] and [B,T,14] with fixed biases per training window.

    The default PyTorch generator advances on each CUDA graph replay. Pass a
    Python float level at capture time. Level zero consumes no random numbers.
    """
    _check(rgb, obs, 5)
    if level == 0:
        return rgb, obs
    return _apply(rgb, obs, _calibration(len(rgb), rgb.device, level, None), level, None)
