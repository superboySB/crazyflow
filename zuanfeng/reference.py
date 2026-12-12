"""Batched flatness references for a rolled rectangular aperture.

The constrained quadratic optimizer is linear in the boundary values. Solve
for its basis once on the host at trace time, then each reset is just a small
matrix product per axis on the training device.
"""

from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

# Nominal cf21B_500 plant from config/dynamics/first_principles/params.toml.
# The planner never observes the randomized plant coefficients in a rollout.
MASS = 0.0434
G = 9.81
DRAG = 0.021643637770852733 / MASS
DRAG_Z = 0.02477138502714662 / MASS
MAX_THRUST = 0.774  # fixed planning estimate, the simulated actuator uses physics.MAX_THRUST
CROSSING_TIME = 0.8
ANGLE_LIMIT = np.pi / 6


@lru_cache(maxsize=16)
def _basis(steps: int, dt: float) -> np.ndarray:
    """Solve three equality-constrained QPs by factoring their KKT systems.

    Dynamics are p' = v, v' = u - drag*v, with piecewise linear u. Positions
    and velocities at each sample are affine in u and the initial conditions.
    The four right-hand sides are p0, v0, u_gate and preferred forward speed.
    """
    gate = round(CROSSING_TIME / dt)
    if gate < 6 or steps < 1:
        raise ValueError("use at least 6 approach intervals and a positive horizon")
    n = max(steps, gate + round(0.48 / dt)) + 1
    decay = np.exp(-DRAG * dt)
    q = (1 - decay) / DRAG
    b1 = (1 - q / dt) / DRAG
    b0 = q - b1
    c0, c1 = (dt / 2 - b0) / DRAG, (dt / 2 - b1) / DRAG

    # Each row maps [u_0, ..., u_N, p0, v0, u_gate, v_goal] to a scalar.
    eye = np.eye(n + 4)
    u = eye[:n]
    p, v = np.zeros_like(u), np.zeros_like(u)
    p[0], v[0], target, speed = eye[n:]
    for i in range(n - 1):
        p[i + 1] = p[i] + q * v[i] + c0 * u[i] + c1 * u[i + 1]
        v[i + 1] = decay * v[i] + b0 * u[i] + b1 * u[i + 1]

    # Penalize the slew and magnitude of the drag-compensated acceleration,
    # with soft crossing and exit speeds. Keep the lift vector aligned with
    # the short side while the aircraft is inside the thickness of the gate.
    diff = np.diff(u, axis=0)
    hessian = diff.T @ diff / dt + 4 * dt * (u.T @ u)
    half = max(1, round(0.04 / dt))
    plateau = u[gate - half : gate + half + 1] - target
    constraints = [u[0], p[gate], *plateau, u[-1]]
    bases = []
    for axis in range(3):  # forward, wide, narrow
        hard = np.array(constraints + ([v[gate]] if axis == 2 else []))
        objective = hessian + 120 * np.outer(v[gate] - speed, v[gate] - speed)
        objective += 100 * np.outer(v[-1] - speed, v[-1] - speed)
        m = len(hard)
        kkt = np.block([[objective[:n, :n], hard[:, :n].T], [hard[:, :n], np.zeros((m, m))]])
        rhs = -np.vstack([objective[:n, n:], hard[:, n:]])
        solution = np.linalg.solve(kkt, rhs)[:n]
        bases.append(np.stack([p, v, u], axis=1) @ np.vstack([solution, np.eye(4)]))
    return np.asarray(bases, dtype=np.float32)[:, : steps + 1]


def plan(
    pos: jax.Array, vel: jax.Array, roll: jax.Array, steps: int = 32, dt: float = 0.04
) -> jax.Array:
    """Return [steps+1, batch, 10] target p, v, roll, pitch, yaw rate, throttle.

    Coordinates are x forward, y left, z up relative to the gate center.
    Roll in radians rotates the wide dimension from +y towards +z.
    The crossing occurs at index round(0.8 / dt). Use static steps and dt.
    """
    c, s = jnp.cos(roll), jnp.sin(roll)

    def rotate(xyz: jax.Array, sine: jax.Array) -> jax.Array:
        x, y, z = (xyz[..., i] for i in range(3))
        return jnp.stack([x, c * y + sine * z, -sine * y + c * z], axis=-1)

    zero = jnp.zeros_like(roll)
    # At the gate only the gravity component along the narrow axis is
    # cancelled. The craft can accelerate along the wide axis without
    # sacrificing clearance. Its thrust direction then exactly matches roll.
    gate_u = jnp.stack([zero, -G * s, zero], axis=-1)
    forward = jnp.stack([zero + 2, zero, zero], axis=-1)
    boundary = jnp.stack([rotate(pos, s), rotate(vel, s), gate_u, forward], axis=-1)
    basis = jnp.asarray(_basis(steps, dt))
    samples = jnp.einsum("atfk,nak->tnaf", basis, boundary)
    p, v, u = (rotate(samples[..., i], -s) for i in range(3))

    # For D = diag(d,d,d_z), the anisotropic part is parallel to thrust.
    # Inverting the translational dynamics gives both orientation and force.
    f = u + jnp.array([0.0, 0.0, G])
    mag = jnp.sqrt(jnp.maximum(1e-8, jnp.sum(f * f, axis=-1)))
    roll_ref = jnp.arctan2(-f[..., 1], jnp.hypot(f[..., 0], f[..., 2]))
    pitch_ref = jnp.arctan2(f[..., 0], f[..., 2])
    angles = jnp.stack([roll_ref, pitch_ref], axis=-1)
    angles = jnp.clip(angles, -ANGLE_LIMIT, ANGLE_LIMIT)
    force = MASS * (mag + (DRAG_Z - DRAG) * jnp.sum(f * v, axis=-1) / mag)
    throttle = jnp.clip(force / MAX_THRUST, 0.0, 1.0)
    controls = jnp.stack([jnp.zeros_like(throttle), throttle], axis=-1)
    return jnp.concatenate([p, v, angles, controls], axis=-1)
