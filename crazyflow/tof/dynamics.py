"""CrazyRL wrench adapter for the public Crazyflow functional Sim pipeline.

The frozen Isaac task applies a body wrench directly every 1/150 s. Its motor
ODE is never integrated. This adapter reproduces that controller and removes
the unrelated native RPM lag, aerodynamic drag and RPM reaction-torque curve.

The plant is an explicit equivalent rigid body: mass is the sum of the five
PhysX links, transverse inertia averages the rotating propellers' principal
axes, and yaw inertia is the free-axis Schur complement of their measured
reset-configuration parallel-axis sum. COM is offset from the observed
root/body origin. Full revolute-link coupling and the PhysX contact solver
remain documented approximation gaps.
See docs/task-design.md and the unchanged sim2sim/reference source.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from jax.scipy.spatial.transform import Rotation

from crazyflow.sim.data import SimStateDeriv

if TYPE_CHECKING:
    from crazyflow.sim.data import SimData


# Computed in float32 as in frozen QuadrotorDynamics.__init__, not in host float64.
_OMEGA_MAX = jnp.float32(24000.0 * math.pi / 30)
MAX_THRUST = jnp.float32(1.358) * (
    jnp.float32(9.96063125e-8) * _OMEGA_MAX**2
    + jnp.float32(-2.55003087e-5) * _OMEGA_MAX
    + jnp.float32(5.84422691e-3)
)


def controller_wrench(
    quat: jax.Array, omega: jax.Array, action: jax.Array, controller_mass: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Return reference body force/torque from already-squashed commands.

    Input ordering is roll angle, pitch angle, yaw rate, collective throttle.
    Efficiency scales only collective force later; it never scales this torque.
    Motor order follows the reference allocation, independent of native RPMs.
    """
    euler = Rotation.from_quat(quat).as_euler("xyz")
    error = (action[..., :2] * (jnp.pi / 6) - euler[..., :2] + jnp.pi) % (2 * jnp.pi) - jnp.pi
    rates = 20 * error - 0.5 * omega[..., :2]
    desired = jnp.concatenate([rates, action[..., 2:3] * (jnp.pi / 1.5)], -1)
    acceleration = jnp.array([20.0, 20.0, 15.0]) * (desired - omega)
    inertia = jnp.array([2.16e-5, 2.16e-5, 4.33e-5]) * (controller_mass[..., None] / 0.049)
    torque = inertia * acceleration + jnp.cross(omega, inertia * omega)
    arm = jnp.float32(0.046) * jnp.sqrt(jnp.float32(0.5))
    kappa = jnp.float32(0.005964552)
    allocation = jnp.array(
        [
            [1.0, 1.0, 1.0, 1.0],
            [arm, -arm, -arm, arm],
            [-arm, -arm, arm, arm],
            [kappa, -kappa, kappa, -kappa],
        ]
    )
    # This orthogonal allocation has the exact analytic pseudoinverse. The
    # reference torch.linalg.pinv differs only in floating-point roundoff.
    inverse = allocation.T / jnp.sum(allocation**2, axis=1)[None]
    wrench = jnp.concatenate([jnp.zeros_like(action[..., :1]), torque], -1)
    differential = wrench @ inverse.T
    collective = action[..., 3:4] * MAX_THRUST / 4
    positive = jnp.maximum(MAX_THRUST / 4 - collective, 0)
    negative = jnp.maximum(collective, 0)
    # Safe denominators make exact zero/full throttle well-defined, including
    # zero desired torque; they do not change any representable interior limit.
    ratio = jnp.where(
        differential > 0,
        differential / jnp.maximum(positive, 1e-30),
        jnp.where(differential < 0, -differential / jnp.maximum(negative, 1e-30), 0),
    )
    differential /= jnp.maximum(1, jnp.max(ratio, axis=-1, keepdims=True))
    motors = jnp.maximum(collective + differential, 0)
    motors = jnp.where(action[..., 3:4] == 0, 0, motors)
    # Preserve the final reference uniform scaling (its limit is collective max).
    motors /= jnp.maximum(1, jnp.max(motors / MAX_THRUST, axis=-1, keepdims=True))
    actual = motors @ allocation.T
    force = jnp.concatenate([jnp.zeros_like(actual[..., :2]), actual[..., :1]], -1)
    return force, actual[..., 1:]


def wrench_dynamics(data: SimData, *, com: jax.Array, angular_damping: float) -> SimStateDeriv:
    """Derivatives for a held world wrench applied at the root/body COM.

    In this explicit profile SimState pos/vel track the reference root origin,
    rather than the aggregate COM. Both are related by the frozen body-frame
    offset ``com``. Angular velocity remains body-frame, wrench buffers world-
    frame, and the public Crazyflow symplectic integrator advances all states.
    """
    state, params = data.states, data.params
    rotation = Rotation.from_quat(state.quat).as_matrix()
    force_body = jnp.einsum("...ji,...j->...i", rotation, state.force)
    torque_body = jnp.einsum("...ji,...j->...i", rotation, state.torque)
    omega = state.ang_vel
    momentum = jnp.einsum("...ij,...j->...i", params.J, omega)
    torque_com = torque_body - jnp.cross(com, force_body)
    alpha = (
        jnp.einsum("...ij,...j->...i", params.J_inv, torque_com - jnp.cross(omega, momentum))
        - angular_damping * omega
    )
    accel_com = state.force / params.mass + params.gravity_vec
    root_correction = jnp.cross(alpha, com) + jnp.cross(omega, jnp.cross(omega, com))
    accel_root = accel_com - jnp.einsum("...ij,...j->...i", rotation, root_correction)
    return SimStateDeriv(
        vel=state.vel,
        ang_vel=omega,
        acc=accel_root,
        ang_acc=alpha,
        rotor_acc=jnp.zeros_like(state.rotor_vel),
    )
