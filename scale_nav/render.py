"""Crazyflow's splax camera for static Habitat Y-up Gaussian scenes."""

from __future__ import annotations

from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import splax

from crazyflow.sim.sensors.splat import viewmats
from crazyflow.sim.splat import SplatData

from .geometry import focal_length


@partial(jax.jit, static_argnames=("size", "focal"))
def _image(splats, position, rotation, size, focal):
    # Both the Gaussian covariance and SH coefficients remain in the PLY frame.
    # Crazyflow viewmats performs the only OpenGL -> OpenCV conversion.
    vm = viewmats(position[None], rotation[None])[0]
    width, height = size
    rgb, _ = splax.render(
        *splats.params,
        viewmat=vm,
        img_shape=(height, width),
        f=(focal, focal),
        c=(width / 2, height / 2),
        background=jnp.zeros(3, dtype=jnp.float32),
    )
    return jnp.round(jnp.clip(rgb, 0, 1) * 255).astype(jnp.uint8)


class Camera:
    """Yaw-stabilized virtual sensor. Inputs are optical centers and OpenGL rotations."""

    def __init__(self, scene: Path, size=(512, 288), device="gpu"):
        self.device = jax.devices(device)[0]
        self.size = size
        params = splax.io.load_ply(Path(scene))
        self.count = len(params[0])
        if not self.count:
            raise ValueError("Empty Gaussian scene")
        self.splats = jax.device_put(SplatData(*params, slices=()), self.device)

    def rgb(self, position, rotation, hfov):
        focal = float(focal_length(self.size[0], hfov))
        xyz, rot = (
            jax.device_put(np.asarray(x, np.float32), self.device) for x in (position, rotation)
        )
        return np.asarray(_image(self.splats, xyz, rot, self.size, focal))
