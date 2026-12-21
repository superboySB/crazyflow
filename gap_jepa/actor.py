"""RGB and inertial attitude are the only observations available to the pilot."""

import jax.numpy as jnp
from jax import Array

from flight import actor, camera
from flight.actor import load
from zuanfeng import physics as ph
from zuanfeng import policy, vision

from . import filters, spatial

__all__ = ["load", "step"]


def step(
    p: policy.Params, rgb: Array, rp: Array, state: tuple[Array, Array] | None
) -> tuple[Array, tuple[Array, Array]]:
    """Use roll-stabilized image features only when present in the checkpoint."""
    if not spatial.enabled(p):
        return actor.step(p, rgb, rp, state)
    if state is None:
        state = (jnp.broadcast_to(ph.NEUTRAL, (len(rgb), 4)), jnp.zeros((len(rgb), 64)))
    prev, h = state
    obs = policy._inputs(vision.features(rgb), rp, prev)
    thumb = camera.thumbnail(rgb).reshape(len(rgb), -1) / 255
    features = jnp.concatenate(
        [obs, thumb, spatial.features(rgb, rp, body=spatial.has_body(p), bank=filters.enabled(p))],
        -1,
    )
    u, h = actor.predict(p, features, h)
    return u, (u, h)
