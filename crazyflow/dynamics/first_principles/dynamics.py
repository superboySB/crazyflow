"""Crazyflow first-principles dynamics for the JAX cinematography simulator.

Adapted from learnsyslab/crazyflow, Copyright © 2025 Martin Schuck, MIT license.
The native rotor model, drag, gyroscopic terms and array conventions are retained.
"""

import jax.numpy as jnp
from jax import Array
from jax.scipy.spatial.transform import Rotation as R


def _quat_dot(quat: Array, ang_vel: Array) -> Array:
    """Calculates the quaternion derivative based on a body angular velocity."""
    # Split angular velocity
    x = ang_vel[..., 0:1]
    y = ang_vel[..., 1:2]
    z = ang_vel[..., 2:3]
    # Skew-symmetric matrix
    ang_vel_skew = jnp.stack(
        [
            jnp.concat((jnp.zeros_like(x), -z, y), axis=-1),
            jnp.concat((z, jnp.zeros_like(x), -x), axis=-1),
            jnp.concat((-y, x, jnp.zeros_like(x)), axis=-1),
        ],
        axis=-2,
    )
    # First to third rows of Xi
    ang_vel_col = jnp.expand_dims(ang_vel, axis=-1)  # (..., 3, 1)
    xi1 = jnp.concat((-ang_vel_skew, ang_vel_col), axis=-1)  # (..., 3, 4)
    # Fourth row of Xi
    xi2 = jnp.concat((-ang_vel, jnp.zeros_like(x)), axis=-1)
    # Combine into Xi
    xi2_exp = jnp.expand_dims(xi2, axis=-2)  # (..., 1, 4)
    xi = jnp.concat((xi1, xi2_exp), axis=-2)  # (..., 4, 4)
    # Quaternion derivative
    quat_exp = jnp.expand_dims(quat, axis=-1)  # (..., 4, 1)
    result = 0.5 * jnp.matmul(xi, quat_exp)  # (..., 4, 1)
    return jnp.squeeze(result, axis=-1)  # (..., 4)


def dynamics(
    pos: Array,
    quat: Array,
    vel: Array,
    ang_vel: Array,
    cmd: Array,
    rotor_vel: Array,
    dist_f: Array | None = None,
    dist_t: Array | None = None,
    *,
    mass: float,
    L: float | Array,
    prop_inertia: float | Array,
    gravity_vec: Array,
    J: Array,
    J_inv: Array,
    rpm2thrust: Array,
    rpm2torque: Array,
    mixing_matrix: Array,
    drag_matrix: Array,
    rotor_dyn_coef: Array,
) -> tuple[Array, Array, Array, Array, Array]:
    r"""Return the Newton–Euler derivatives of a quadrotor.

    The command is four motor angular velocities in RPM. Forces and torques are
    computed internally using quadratic thrust and torque curves, the mixing matrix,
    and the motor arm length.

    Based on the quaternion dynamics from <https://www.dynsyslab.org/wp-content/papercite-data/pdf/mckinnon-robot20.pdf>

    Args:
        pos: Position of the drone (m).
        quat: Quaternion of the drone (xyzw).
        vel: Velocity of the drone (m/s).
        ang_vel: Angular velocity of the drone (rad/s).
        cmd: Motor speeds (RPMs).
        rotor_vel: Current angular velocity of the four motors (RPM).
        dist_f: Disturbance force (N) in the world frame acting on the CoM.
        dist_t: Disturbance torque (Nm) in the world frame acting on the CoM.

        mass: Mass of the drone (kg).
        L: Distance of the motors to the body axes (m). Shared (1,) or one value per motor (4,).
        prop_inertia: Combined inertia of one propeller and its motor (kg m^2). Shared (1,) or one
            value per motor (4,).
        gravity_vec: Gravity vector (m/s^2). We assume the gravity vector points downwards, e.g.
            [0, 0, -9.81].
        J: Inertia matrix (kg m^2).
        J_inv: Inverse inertia matrix (1/kg m^2).
        rpm2thrust: Thrust curve coefficients [k_f0, k_f1, k_f2] for rotor speeds in RPM. Shared
            (1, 3) or one curve per motor (4, 3).
        rpm2torque: Torque curve coefficients [k_t0, k_t1, k_t2] for rotor speeds in RPM. Shared
            (1, 3) or one curve per motor (4, 3).
        mixing_matrix: Mixing matrix of motor placement and spin direction (3x4).
        drag_matrix: Drag coefficients in matrix form (N/(m/s), 3x3).
        rotor_dyn_coef: Rotor dynamics coefficients, viscous damping and drag on spin-up followed by
            viscous damping and drag on spin-down. Shared (1, 4) or one set per motor (4, 4).

    Note:
        All array parameters accept leading batch axes (N, M) to vary per world and per drone.
        Per-motor parameters carry a motor axis of size 1 when shared, so that the per-world layout
        is e.g. (N, M, 1, 3) for a shared and (N, M, 4, 3) for a per-motor thrust curve.

    Warning:
        Do not use quat_dot directly for integration! Only usage of ang_vel is mathematically
        correct. If you still decide to use quat_dot to integrate, ensure unit length!
        More information: <https://ahrs.readthedocs.io/en/latest/filters/angular.html>
    """
    rot = R.from_quat(quat)  # from body to world
    rot_mat = rot.inv().as_matrix()  # from world to body
    # Rotor dynamics
    acc1, acc2 = rotor_dyn_coef[..., 0], rotor_dyn_coef[..., 1]
    dec1, dec2 = rotor_dyn_coef[..., 2], rotor_dyn_coef[..., 3]
    rotor_vel_dot = jnp.where(
        cmd > rotor_vel,
        acc1 * (cmd - rotor_vel) + acc2 * (cmd**2 - rotor_vel**2),
        dec1 * (cmd - rotor_vel) + dec2 * (cmd**2 - rotor_vel**2),
    )
    # Creating force and torque vector
    k0, k1, k2 = rpm2thrust[..., 0], rpm2thrust[..., 1], rpm2thrust[..., 2]
    forces_motor = k0 + k1 * rotor_vel + k2 * rotor_vel**2
    forces_motor_tot = jnp.sum(forces_motor, axis=-1)
    zeros = jnp.zeros_like(forces_motor_tot)
    forces_motor_vec = jnp.stack((zeros, zeros, forces_motor_tot), axis=-1)
    forces_motor_vec_world = rot.apply(forces_motor_vec)
    force_gravity = gravity_vec * mass
    force_drag = (rot_mat.mT @ (drag_matrix @ (rot_mat @ vel[..., None])))[..., 0]

    c0, c1, c2 = rpm2torque[..., 0], rpm2torque[..., 1], rpm2torque[..., 2]
    torques_motor = c0 + c1 * rotor_vel + c2 * rotor_vel**2
    # Weight each motor force by its arm length before mixing to support per-motor arm lengths
    lever = jnp.asarray([1.0, 1.0, 0.0], dtype=forces_motor.dtype)
    torque_thrust = (mixing_matrix @ (forces_motor * L)[..., None])[..., 0] * lever
    torque_drag = (mixing_matrix @ (torques_motor)[..., None])[..., 0] * jnp.stack(
        [jnp.asarray(0.0), jnp.asarray(0.0), jnp.asarray(1.0)]
    )
    # convert rotor speed from RPM to rad/s for physical calculations
    rpm_to_rad = 2 * jnp.pi / 60
    rotor_vel_rads = rotor_vel * rpm_to_rad
    rotor_vel_dot_rads = rotor_vel_dot * rpm_to_rad
    # Angular momentum of the propellers along the body z-axis, weighted per motor by its inertia
    spin = mixing_matrix[..., -1, :] * prop_inertia
    rotor_momentum = jnp.sum(spin * rotor_vel_rads, axis=-1)
    rotor_momentum_dot = jnp.sum(spin * rotor_vel_dot_rads, axis=-1)
    torque_inertia = jnp.stack(
        [ang_vel[..., 1] * rotor_momentum, -ang_vel[..., 0] * rotor_momentum, rotor_momentum_dot],
        axis=-1,
    )
    torque_vec = torque_thrust + torque_drag + torque_inertia

    # Linear equation of motion
    forces_sum = forces_motor_vec_world + force_gravity + force_drag
    if dist_f is not None:
        forces_sum = forces_sum + dist_f

    pos_dot = vel
    vel_dot = forces_sum / mass

    # Rotational equation of motion
    if dist_t is not None:
        torque_vec = torque_vec + rot.apply(dist_t, inverse=True)
    quat_dot = _quat_dot(quat, ang_vel)
    torque_vec = torque_vec - jnp.linalg.cross(ang_vel, (J @ ang_vel[..., None])[..., 0])
    ang_vel_dot = (J_inv @ torque_vec[..., None])[..., 0]
    return pos_dot, quat_dot, vel_dot, ang_vel_dot, rotor_vel_dot
