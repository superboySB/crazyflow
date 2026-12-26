"""Frozen dani-yopo JAX ResNet-18, flown with the RGB planner's Crazyflie tracker."""

import hashlib
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from crazyflow import physics

from . import flight, infer, pilot, planner, ranging

DEFAULT = Path("data/rgb_yopo/yopo-default.npz")
WEIGHT = Path("data/rgb_yopo/yopo-epoch50.npz")
_DIGEST = {
    DEFAULT: "03ddc17211c2e87e039d3e633a0020a3367d44f92eed89542a5e6be31b19c055",
    WEIGHT: "2a23bc41a6e29985db58b383512a7ef61a1827d391fc721739816ed081ef7af6",
}
SPEED = 6.0
# The RGB implementation uses a half-scale lattice with an identical base duration.
_SCALE = SPEED / planner.SPEED
_V, _U = np.indices((90, 160), dtype=np.float32)
_RAYS = np.stack((np.ones_like(_U), (80 - _U) / 80, (45 - _V) / 80), -1).reshape(-1, 3)


def load(weight):
    """Keep only inference tensors in the dynamic JIT arguments."""
    if not weight.is_file():
        raise FileNotFoundError(f"Missing {weight}. Run ./fetch-yopo first.")
    with weight.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != _DIGEST[weight]:
            raise ValueError(f"Wrong dani-yopo checkpoint: {weight}")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as archive:
            return jax.device_put(
                {k: archive[k] for k in archive.files if not k.endswith("num_batches_tracked")}
            )


def depth_image(boxes, pos, rotation, space_scale=1.0):
    """Single 160 x 90 optical-Z frame, nearest resized and quantized as in dani-yopo."""
    limit = 20.0 * space_scale
    depth = ranging.cast(boxes, pos, _RAYS @ rotation.T, limit).reshape(90, 160)
    resized = depth[jnp.arange(96) * 90 // 96]
    return jnp.floor(resized[..., None] * (255.0 / limit)) / 255.0


def predict(params, depth, obs):
    """Return relative PVA boundaries and costs for all 15 primitives, in body axes."""
    root = "image_backbone.cnn."

    def conv(x, key, stride=1):
        kernel = params[key + ".weight"]
        pad = kernel.shape[0] // 2
        return jax.lax.conv_general_dilated(
            x,
            kernel,
            (stride, stride),
            ((pad, pad), (pad, pad)),
            dimension_numbers=("NHWC", "HWIO", "NHWC"),
            precision="highest",
        )

    def bn(x, key):
        x = (x - params[key + ".running_mean"]) * jax.lax.rsqrt(params[key + ".running_var"] + 1e-5)
        return x * params[key + ".weight"] + params[key + ".bias"]

    x = jax.nn.relu(bn(conv(depth, root + "conv1", 2), root + "bn1"))
    for layer in range(1, 5):
        for block in range(2):
            key = root + f"layer{layer}.{block}."
            skip = x
            if not block:
                skip = bn(conv(x, key + "downsample.0", 2), key + "downsample.1")
            x = jax.nn.relu(bn(conv(x, key + "conv1", 1 if block else 2), key + "bn1"))
            x = jax.nn.relu(bn(conv(x, key + "conv2"), key + "bn2") + skip)
    features = conv(x, root + "output_layer")
    normalized = planner.normalize(obs / _SCALE).reshape(-1, 1, 3, 3)
    primitive = jnp.matmul(normalized, planner.ROTATION, precision="highest")
    x = jnp.concatenate((primitive.reshape(-1, 3, 5, 9), features), -1)
    for index in (0, 2, 4):
        key = f"yopo_head.model.{index}"
        x = conv(x, key) + params[key + ".bias"]
        if index != 4:
            x = jax.nn.relu(x)
    logits = x.reshape(-1, 15, 10)
    boundaries = planner.boundary(logits, obs / _SCALE) * _SCALE
    return boundaries, jax.nn.softplus(logits[..., 9])


@partial(jax.jit, static_argnames=("frames", "speed", "space_scale"))
def _rollout(params, start, goal, boxes, frames, speed, space_scale):
    # Physical p(t) = q * p_network(r * t), so v and a scale as q*r and q*r**2.
    ratio = speed / (SPEED * space_scale)
    factors = infer.scale(ratio) * space_scale
    matrix = planner.weights(np.arange(1, flight.SUBSTEPS + 1) * physics.DT * ratio)
    camera = jax.vmap(partial(depth_image, space_scale=space_scale))
    initial = flight.reset(start, goal)

    def plan(carry, _):
        x, ref, yaw = carry
        rot = physics.rotation(x)
        depth = camera(boxes, x[:, :3], rot)
        delta = goal - ref[:, 0]
        obs = (
            jnp.stack((ref[:, 1] / factors[1], ref[:, 2] / factors[2], delta / space_scale), 1)
            @ rot
        )
        curves, costs = predict(params, depth, obs)
        selected = curves[jnp.arange(len(x)), costs.argmin(-1)] @ rot.mT
        targets = (matrix[:, None] @ selected) * factors
        targets = targets.at[:, :, 0].add(ref[None, :, 0])

        # Match flight.make_step's heading, planning interval and CTBR controller.
        direction = delta / planner.norm(delta)[:, None] + 0.45 * ref[:, 1] / speed
        diff = jnp.arctan2(direction[:, 1], direction[:, 0]) - yaw
        yaw = yaw + jnp.clip(jnp.arctan2(jnp.sin(diff), jnp.cos(diff)), -0.12, 0.12)

        def command(state, target):
            new, ticks, _ = pilot.step(state, target, yaw)
            return new, ticks

        x, ticks = jax.lax.scan(command, x, targets)
        return (x, targets[-1], yaw), ticks

    _, ticks = jax.lax.scan(plan, (initial.x, initial.ref, initial.yaw), None, length=frames)
    return ticks.transpose(3, 0, 1, 2, 4).reshape(len(start), -1, 17)


def make(speed=3.0, weight=WEIGHT, space_scale=1.0):
    """Prepare a checkpoint once. Return 150 Hz states without the initial state."""
    if not np.isfinite([speed, space_scale]).all() or min(speed, space_scale) <= 0:
        raise ValueError("Expected positive speed and space scale")
    params = load(weight)

    def run(start, goal, boxes, seconds):
        frames = round(seconds / flight.PERIOD)
        if not np.isclose(frames * flight.PERIOD, seconds) or frames <= 0:
            raise ValueError("Expected a positive multiple of 0.1 s")
        return _rollout(params, start, goal, boxes, frames, speed, space_scale)

    return run
