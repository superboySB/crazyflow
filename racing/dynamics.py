"""Free-flight CTBR adapter around Crazyflow's actual Crazyflie dynamics.

The 17-dimensional state is ``[p_world(3), q_xyzw(4), v_world(3),
w_body(3), motor_rpm(4)]``. Commands are ``[total_thrust_N, w_body_setpoint(3)]``.
The native Mellinger allocation and identified motor model are retained. Only
the rate-controller gains that introduce attitude feedback or controller memory
are explicitly disabled, identically for every compared learning algorithm.
"""

from __future__ import annotations

import hashlib
import math
import os
from functools import partial
from pathlib import Path

os.environ.setdefault("SCIPY_ARRAY_API", "1")

import jax
import jax.numpy as jnp
import numpy as np

from crazyflow.control.core import load_fn_params as load_control_params
from crazyflow.control.mellinger import body_rate2force_torque, force_torque2rotor_vel
from crazyflow.control.transform import motor_force2rotor_vel
from crazyflow.dynamics import load_fn_params as load_dynamics_params
from crazyflow.dynamics.first_principles import dynamics as first_principles_dynamics


def _quaternion_step(quat, angular_velocity, dt):
    """Angular velocity SO(3) exponential with finite derivatives at zero.

    This has the same forward result as Crazyflow's quaternion integrator. Its local
    small-angle series keeps the mathematically nonzero derivative at zero rate;
    Crazyflow's historical ``smallest_normal`` guard masks that derivative.
    """
    vector = angular_velocity * dt
    angle2 = jnp.sum(vector * vector, axis=-1, keepdims=True)
    # Both branches must remain finite under reverse-mode differentiation.
    angle = jnp.sqrt(jnp.maximum(angle2, jnp.asarray(1e-12, vector.dtype)))
    scale = jnp.where(
        angle2 < 1e-8, 0.5 - angle2 / 48.0 + angle2 * angle2 / 3840.0, jnp.sin(0.5 * angle) / angle
    )
    scalar = jnp.where(
        angle2 < 1e-8, 1.0 - angle2 / 8.0 + angle2 * angle2 / 384.0, jnp.cos(0.5 * angle)
    )
    delta_vector = vector * scale
    quat = quat / jnp.maximum(jnp.linalg.norm(quat, axis=-1, keepdims=True), 1e-12)
    q_vector, q_scalar = quat[..., :3], quat[..., 3:4]
    new_vector = q_scalar * delta_vector + scalar * q_vector + jnp.cross(q_vector, delta_vector)
    new_scalar = q_scalar * scalar - jnp.sum(q_vector * delta_vector, axis=-1, keepdims=True)
    result = jnp.concatenate((new_vector, new_scalar), axis=-1)
    return result / jnp.maximum(jnp.linalg.norm(result, axis=-1, keepdims=True), 1e-12)


class CrazyfliePhysics:
    """Differentiable, batched CTBR dynamics without a MuJoCo/MJX state builder.

    ``step`` accepts any leading batch shape. All physical coefficients come
    from the repository's named Crazyflow drone configuration, without edits.
    At the default settings a control step is five 2 ms physics/controller ticks.
    """

    state_dim = 17
    action_dim = 4

    def __init__(self, drone="cf21B_500", dt=0.01, substeps=5):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        if not isinstance(substeps, int) or isinstance(substeps, bool) or substeps <= 0:
            raise ValueError("substeps must be a positive integer")
        self.drone = str(drone)
        self.dt = float(dt)
        self.substeps = substeps
        self.physics_dt = self.dt / self.substeps
        self.integration_coef = (self.substeps + 1) / (2 * self.substeps) * self.dt
        self.controller_frequency = round(1.0 / self.physics_dt)
        if not math.isclose(self.controller_frequency * self.physics_dt, 1.0, abs_tol=1e-10):
            raise ValueError("dt/substeps must correspond to an integer controller frequency")
        self.params = {
            name: jnp.asarray(value, dtype=jnp.float32)
            for name, value in load_dynamics_params(first_principles_dynamics, self.drone).items()
        }
        self.control_params = {
            name: jnp.asarray(value, dtype=jnp.float32)
            for name, value in load_control_params(body_rate2force_torque, self.drone).items()
        }
        # Native public API explicitly supports these overrides for a rate-only
        # servo. In particular kd_omega=0 removes previous-rate/command memory.
        for name in ("kR", "ki_m", "kd_omega"):
            self.control_params[name] = jnp.zeros_like(self.control_params[name])
        self.allocation_params = {
            name: jnp.asarray(value, dtype=jnp.float32)
            for name, value in load_control_params(force_torque2rotor_vel, self.drone).items()
        }
        self.mass = float(self.params["mass"])
        self.max_thrust = 4.0 * float(self.allocation_params["thrust_max"])
        self.drag_matrix = self.params["drag_matrix"]
        self.rpm2thrust = self.params["rpm2thrust"]
        self.hover_rpm = float(
            motor_force2rotor_vel(
                jnp.asarray(self.mass * 9.81 / 4.0, dtype=jnp.float32), self.rpm2thrust
            )
        )
        self.max_rpm = float(
            motor_force2rotor_vel(self.allocation_params["thrust_max"], self.rpm2thrust)
        )

    def rpm_for_thrust(self, thrust):
        """Equal-motor RPM for a total thrust, with the native force curve.

        This initializes rotor state at a reference frame; it is not an
        instantaneous-actuation shortcut in ``step``.
        """
        thrust = jnp.asarray(thrust, dtype=jnp.float32)
        rpm = motor_force2rotor_vel(jnp.clip(thrust, 0.0, self.max_thrust) / 4.0, self.rpm2thrust)
        return jnp.broadcast_to(rpm[..., None], (*rpm.shape, 4))

    def motor_command(self, state, command):
        """Native pure-P rate servo and native PWM/motor allocation, in RPM."""
        thrust = jnp.clip(command[..., :1], 0.0, self.max_thrust)
        native_command = jnp.concatenate((command[..., 1:4], thrust), axis=-1)
        force, torque, _ = body_rate2force_torque(
            state[..., 3:7],
            state[..., 10:13],
            native_command,
            ctrl_freq=self.controller_frequency,
            **self.control_params,
        )
        rpm = force_torque2rotor_vel(force, torque, **self.allocation_params)
        return jnp.clip(rpm, 0.0, self.max_rpm)

    def substep(self, state, command):
        """One native Newton–Euler/motor evaluation and symplectic Euler tick."""
        motor_command = self.motor_command(state, command)
        pos, quat = state[..., :3], state[..., 3:7]
        velocity, angular_velocity = state[..., 7:10], state[..., 10:13]
        rpm = state[..., 13:17]
        velocity_dot, _, acceleration, angular_acceleration, rotor_acceleration = (
            first_principles_dynamics(
                pos=pos,
                quat=quat,
                vel=velocity,
                ang_vel=angular_velocity,
                cmd=motor_command,
                rotor_vel=rpm,
                **self.params,
            )
        )
        h = self.physics_dt
        next_velocity = velocity + h * acceleration
        next_angular_velocity = angular_velocity + h * angular_acceleration
        return jnp.concatenate(
            (
                pos + h * next_velocity,
                _quaternion_step(quat, next_angular_velocity, h),
                next_velocity,
                next_angular_velocity,
                rpm + h * rotor_acceleration,
            ),
            axis=-1,
        )

    @partial(jax.jit, static_argnums=0)
    def step(self, state, command):
        """Advance one control interval, holding the CTBR command constant."""
        if state.shape[-1] != 17 or command.shape[-1] != 4:
            raise ValueError("Expected state (...,17) and CTBR command (...,4)")
        if state.shape[:-1] != command.shape[:-1]:
            raise ValueError("State and command must have identical leading batch dimensions")
        return jax.lax.fori_loop(0, self.substeps, lambda _, x: self.substep(x, command), state)

    def metadata(self):
        """JSON-serializable coefficients and the precise controlled plant."""
        root = Path(__file__).resolve().parents[1]
        source_paths = (
            "crazyflow/dynamics/first_principles/dynamics.py",
            "crazyflow/dynamics/first_principles/params.toml",
            "crazyflow/dynamics/params.toml",
            "crazyflow/control/mellinger/control.py",
            "crazyflow/control/mellinger/params.toml",
            "crazyflow/control/transform.py",
            "crazyflow/sim/integration.py",
        )
        return {
            "drone": self.drone,
            "state": ["p_world[3]", "q_xyzw[4]", "v_world[3]", "w_body[3]", "rotor_rpm[4]"],
            "action": ["total_thrust_N", "wx_body_rad_s", "wy_body_rad_s", "wz_body_rad_s"],
            "dt": self.dt,
            "substeps": self.substeps,
            "physics_dt": self.physics_dt,
            "integration_coef": self.integration_coef,
            "controller_frequency_hz": self.controller_frequency,
            "mass_kg": self.mass,
            "max_total_thrust_N": self.max_thrust,
            "hover_rpm": self.hover_rpm,
            "integrator": "symplectic_euler",
            "quaternion_integration": "right-multiplied by SO(3) exponential at updated body rate",
            "zero_rate_gradient": (
                "analytic small-angle quaternion series (forward-equivalent to Crazyflow)"
            ),
            "floor_clipping": False,
            "controller": "Crazyflow Mellinger pure-P rate servo; native PWM allocation",
            "gain_overrides": {name: [0.0, 0.0, 0.0] for name in ("kR", "ki_m", "kd_omega")},
            "dynamics_parameters": {k: np.asarray(v).tolist() for k, v in self.params.items()},
            "controller_parameters": {
                k: np.asarray(v).tolist() for k, v in self.control_params.items()
            },
            "allocation_parameters": {
                k: np.asarray(v).tolist() for k, v in self.allocation_params.items()
            },
            "source_sha256": {
                path: hashlib.sha256((root / path).read_bytes()).hexdigest()
                for path in source_paths
            },
        }
