"""On-device sampling of paired observations. No demonstration trajectory labels."""

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.spatial.transform import Rotation

from . import splat, world


def load_pairs(path):
    """Load registered pairs for stage II only. No planning labels are required."""
    with np.load(path, allow_pickle=False) as z:
        images, depth, pose = z["images"], z["depth"], z["pose"]
    n = len(images)
    if (
        not n
        or images.dtype != np.uint8
        or images.shape != (n, 2, 48, 80, 3)
        or depth.shape != (n, 48, 80)
        or pose.shape != (n, 7)
        or not np.isfinite(pose).all()
        or not np.isfinite(depth).all()
        or not np.allclose(np.linalg.norm(pose[:, :4], axis=-1), 1, atol=1e-3)
        or depth.min() < 0
        or depth.max() > world.FAR
    ):
        raise ValueError(f"Invalid RGB-D pairs in {path}")
    return jax.device_put(dict(images=images, depth=depth.astype("f"), pose=pose.astype("f")))


def mix_pairs(batch, pairs, key):
    """Replace the last half of a distillation batch, retaining synthetic regularization."""
    n = len(batch["pose"]) // 2
    idx = jax.random.randint(key, (n,), 0, len(pairs["pose"]))
    for k, array in pairs.items():
        values = array[idx]
        if k == "images":
            values = values.astype(jnp.float32) / 255
        batch[k] = batch[k].at[-n:].set(values)
    return batch


def relative_pose(previous_pos, previous_rot, pos, rot):
    q = Rotation.from_matrix(rot.mT @ previous_rot).as_quat()
    shift = (rot.mT @ (previous_pos - pos)[..., None])[..., 0]
    return jnp.concatenate((jnp.where(q[:, 3:] < 0, -q, q), shift), -1)


def random_boxes(key, batch):
    """Mixture of poles, raised beams and boxes, including partial partitions."""
    u = jax.random.uniform(key, (batch, 17, 10))
    z = u[..., 2]
    high = z < 0.12
    half_z = jnp.where(high, 0.20 + 0.7 * z, 0.25 + 1.85 * jnp.sqrt(z))
    half_y = jnp.where(u[..., 5] < 0.12, 0.8 + u[..., 4] * 1.7, 0.10 + u[..., 4] ** 2 * 0.56)
    half_x = 0.10 + 0.42 * u[..., 3]
    x = 0.15 + 7 * u[..., 0]
    y = (u[..., 1] - 0.5) * 9
    # Bias one thin obstacle towards the camera centre, and keep the start clear.
    x = x.at[:, 0].set(1.0 + u[:, 0, 0] * 4.6)
    y = y.at[:, 0].set((u[:, 0, 1] - 0.5) * 3.3)
    x = jnp.where(jnp.abs(y) < half_y + 0.45, jnp.maximum(x, 0.57 + half_x), x)
    xyz = jnp.stack((x, y, jnp.where(high, 2 + u[..., 6], half_z)), -1)
    size = jnp.stack((half_x, half_y, half_z), -1)
    blocks = jnp.concatenate((xyz, size, 0.16 + u[..., 7:] * 0.66), -1)
    shell = jnp.broadcast_to(
        jnp.array([[4, 0, -0.1, 10, 7, 0.1], [4, 0, 4.1, 10, 7, 0.1]]), (batch, 2, 6)
    )
    shell = shell.at[:, 1, 2].set(jnp.where(z[:, 1] < 0.42, 9, 4.1))
    walls = jnp.concatenate((shell, 0.31 + 0.37 * u[:, :2, 7:]), -1)
    return jnp.concatenate((walls, blocks), 1)


def illuminate(key, previous, current, last, pos, other, rot, old_depth, depth):
    """Shared random illumination fields anchored in the world, never in the image."""
    u = jax.random.uniform(key, (len(pos), 10))
    gain = (0.62 + 0.72 * u[:, :1]) * (0.72 + 0.56 * u[:, 1:4])
    axis = (u[:, 4:7] - 0.5) * 7
    phase = u[:, 7] * 6.28
    strength = jnp.where(u[:, 8] < 0.35, 0, u[:, 8] * 0.65)

    def light(image, p, rotation, z):
        proj = (rotation.mT @ axis[..., None])[..., 0]
        angle = jnp.einsum("hwc,bc->bhw", world.RAYS, proj) * z
        angle += (phase + (p * axis).sum(-1))[:, None, None]
        shadow = jnp.clip(2 * jnp.sin(angle) + 0.5, 0, 1) * (z < world.FAR)
        gain_map = gain[:, None, None] * (1 - strength[:, None, None] * shadow)[..., None]
        return jnp.where((u[:, 9] < 0.24)[:, None, None, None], image, image * gain_map)

    return light(previous, last, other, old_depth), light(current, pos, rot, depth)


def sample(key, batch, rgb=True, splat_count=0, robust=False, materials=False):
    geometry, state, perturb = jax.random.split(key, 3)
    boxes = random_boxes(geometry, batch)
    u = jax.random.uniform(state, (batch, 16), minval=-1, maxval=1)
    if robust:
        # Include sparser views and endpoints approaching from a wider bearing.
        leave = 3 + (14 * jnp.clip(u[:, 15] + 1, 0, 1)).astype(int)
        far = jnp.arange(17) >= leave[:, None]
        boxes = boxes.at[:, 2:, 0].add(far * 80.0)
    pos = jnp.stack((0 * u[:, 0], 0 * u[:, 0], 1.75 + u[:, 0] * 1.05), -1)
    idle = u[:, 1:2] < -0.75
    v = jnp.where(idle, 0, jnp.array([1.48, 0, 0]) + u[:, 2:5] * jnp.array([1.6, 0.99, 0.58]))
    a = jnp.where(idle, 0, u[:, 5:8] * jnp.array([2.6, 2.7, 1.6]))
    # Bias pitch and bank toward a quadrotor accelerating in the sampled direction.
    roll = -a[:, 1] * 0.09 + 0.10 * u[:, 8]
    pitch = a[:, 0] * 0.09 + 0.10 * u[:, 9]
    angles = jnp.stack((roll, pitch, 0.17 * u[:, 10]), -1)
    rot = Rotation.from_euler("xyz", angles).as_matrix()
    goal = jnp.stack((1 + u[:, 11] * 0.12, 0.55 * u[:, 12], 0.23 * u[:, 13]), -1)
    goal *= jnp.minimum(5.0, 5 + 5 * u[:, 14:15])
    if robust:
        near = jax.random.uniform(jax.random.fold_in(key, 20), (batch, 3))
        bearing = (near[:, 0] - 0.5) * 2.5
        local = jnp.stack((jnp.cos(bearing), jnp.sin(bearing), u[:, 13] * 0.42), -1)
        goal = jnp.where(near[:, 1:2] < 0.24, local * (0.45 + 1.85 * near[:, 2:]), goal)
    obs = jnp.stack((v, a, goal), 1) @ rot
    current, depth = jax.vmap(world.render)(boxes, pos, rot)
    values = dict(boxes=boxes, pos=pos, rot=rot, obs=obs, depth=depth)
    if rgb:
        delta = jax.random.normal(perturb, (batch, 7))
        last = pos - v * 0.1 + a * 0.005
        other = Rotation.from_euler(
            "xyz", angles + jnp.where(idle, 0, delta[:, :3] * 0.045)
        ).as_matrix()
        previous, old_depth = jax.vmap(world.render)(boxes, last, other)
        if materials:
            # Vary the strength of texture and colour. Both views use the same
            # finish. Splat examples below still retain their original textures.
            mix = jax.random.uniform(jax.random.fold_in(key, 27), (batch, 1, 1, 1))
            mix = jnp.clip((mix - 0.35) * 5, 0, 1)

            def recolor(image, p, rotation):
                gray, _ = jax.vmap(world.untextured)(boxes, p, rotation)
                return image + mix * (gray - image)

            previous = recolor(previous, last, other)
            current = recolor(current, pos, rot)
        if splat_count:
            # Only the visual input changes. The registered solid scene supervises
            # both the depth expert and ESDF, independent of Gaussian opacity.
            keys = jax.random.split(jax.random.fold_in(key, 19), splat_count)
            clouds = jax.vmap(splat.sample_boxes)(boxes[:splat_count], keys)

            def replace(images, positions, rotations):
                color, _ = jax.vmap(splat.render)(
                    clouds, positions[:splat_count], rotations[:splat_count]
                )
                return images.at[:splat_count].set(color)

            previous = replace(previous, last, other)
            current = replace(current, pos, rot)
        if robust:
            previous, current = illuminate(
                jax.random.fold_in(key, 21),
                previous,
                current,
                last,
                pos,
                other,
                rot,
                old_depth,
                depth,
            )
        images = jnp.stack((previous, current), 1)
        gain = 1 + (delta[:, 3:6] * 0.035 + delta[:, 6:] * 0.075)
        values.update(
            images=jnp.clip(images * gain[:, None, None, None, :], 0, 1),
            pose=relative_pose(last, other, pos, rot),
        )
    return values
