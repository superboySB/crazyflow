"""Range sensors on the exact solids used by the Crazyflow collision check."""

import jax.numpy as jnp


def cast(boxes, origins, rays, limit):
    """First hit per ray, in units of its direction vector (unit or optical-Z).

    One world, [N,3] directions and either one origin or [N,3] origins.
    Ignore padding. Return zero if a sensor lies inside a solid.
    """
    inv = 1 / jnp.where(jnp.abs(rays) < 1e-8, 1e-8, rays)
    delta = boxes[:, :3] - origins[..., None, :]
    center = delta * inv[:, None]
    extent = boxes[:, 3:6] * jnp.abs(inv[:, None])
    near = jnp.maximum((center - extent).max(-1), 0)
    far = (center + extent).min(-1)
    valid = (far >= near) & (boxes[:, 3:6] > 0).all(-1)
    return jnp.minimum(jnp.where(valid, near, limit).min(-1), limit)
