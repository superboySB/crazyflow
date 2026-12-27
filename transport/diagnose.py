"""Independent geometry checks against the actual sampled circles, using no LiDAR."""

import jax.numpy as jnp


def clearances(agent, center, radius, obj, num, agent_radius, side):
    """Return signed minimum disc/circle and polygon/circle boundary separations.

    The payload is a regular CCW polygon. Each edge has exactly the same length
    in all scenarios, including when the network uses zero-padded agent slots.
    """
    slots = jnp.arange(agent.shape[1])
    valid = (slots < num)[None, :, None] & (radius > 0)[None, None, :]
    delta = agent[:, :, None, :2] - center[None, None]
    gap = jnp.linalg.norm(delta, axis=-1) - radius[None, None, :] - agent_radius
    disc = jnp.where(valid, gap, jnp.inf).min()
    angle = obj[:, None, 4] + (2 * jnp.pi / num) * slots[None]
    vertex = obj[:, None, :2] + side / (2 * jnp.sin(jnp.pi / num)) * jnp.stack(
        [jnp.cos(angle), jnp.sin(angle)], axis=-1
    )
    edge = vertex[:, (slots + 1) % num] - vertex
    edge = edge[:, :, None]
    offset = center[None, None] - vertex[:, :, None]
    t = (edge * offset).sum(-1, keepdims=True) / side**2
    point_dist = jnp.linalg.norm(offset - jnp.clip(t, 0.0, 1.0) * edge, axis=-1)
    dist = jnp.where(valid, point_dist, jnp.inf).min(axis=1)
    ccw = edge[..., 0] * offset[..., 1] - edge[..., 1] * offset[..., 0]
    inside = jnp.where(valid, ccw >= 0, True).all(axis=1) & (radius > 0)[None]
    poly = (jnp.where(inside, -dist, dist) - radius[None]).min()
    return disc, poly


def audit(path, env, stats):
    state = path.graph.env_states
    radii = state.obstacle.radius[0]
    disc, poly = clearances(
        state.agent,
        state.obstacle.center[0],
        radii,
        state.object[:, 0],
        state.real_num_agents[0],
        env.agent_radius,
        env.polygon_length,
    )
    return dict(
        n_obstacles=(radii > 0).sum(),
        disc_clearance=disc,
        poly_clearance=poly,
        missed=stats["team_safe"] & ((disc < 0) | (poly < 0)),
        audited=stats["delivered"] & (disc >= 0) & (poly >= 0),
    )
