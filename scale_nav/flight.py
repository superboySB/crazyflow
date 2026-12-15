"""Fixed-height navigation using Crazyflow's state controller and rotor dynamics."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from crazyflow import Control, Drone, Dynamics, Sim
from crazyflow.control.transform import motor_force2rotor_vel
from crazyflow.sim.functional import state_control

PHYSICS_HZ = 500
CONTROL_HZ = 100
POLICY_HZ = 4
TICKS = PHYSICS_HZ // POLICY_HZ
UPDATES = CONTROL_HZ // POLICY_HZ


def _pose(data):
    x, y, z, w = data.states.quat[0, 0]
    yaw = jnp.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return jnp.concatenate((data.states.pos[0, 0], yaw[None]))


def _build_step(sim):
    """Compile a full policy interval, preserving every tick for collision checks."""
    physics = sim.build_step_fn()

    def tick(data, _):
        data = physics(data)
        return data, _pose(data)

    def update(data, command):
        data = state_control(data, command[None, None, :])
        return jax.lax.scan(tick, data, length=PHYSICS_HZ // CONTROL_HZ)

    @jax.jit
    def advance(data, action, height):
        x, y, _, yaw = _pose(data)
        fwd, right, cw = action
        c, s = jnp.cos(yaw), jnp.sin(yaw)
        delta = jnp.array([c * fwd + s * right, s * fwd - c * right, 0.0])
        velocity = delta * POLICY_HZ
        # cf21B_500 has isotropic horizontal drag. Cancel it at cruising speed.
        acceleration = -data.params.drag_matrix @ velocity / data.params.mass
        # Nudge toward the new velocity over two policy intervals. Using the
        # whole velocity error in one interval overshoots on abrupt reversals.
        acceleration += 0.5 * POLICY_HZ * (velocity - data.states.vel[0, 0].at[2].set(0.0))
        phase = jnp.arange(UPDATES) / UPDATES
        pos = jnp.array([x, y, height]) + phase[:, None] * delta
        # Sample heading at the midpoint of the 10 ms zero-order hold.
        half_yaw = (yaw - cw * (phase + 0.5 / UPDATES)) / 2
        cmd = jnp.zeros((UPDATES, 16), dtype=pos.dtype)
        cmd = cmd.at[:, :3].set(pos).at[:, 3:6].set(velocity).at[:, 6:9].set(acceleration)
        cmd = cmd.at[:, 11].set(jnp.sin(half_yaw)).at[:, 12].set(jnp.cos(half_yaw))
        cmd = cmd.at[:, 15].set(-cw * POLICY_HZ)
        data, path = jax.lax.scan(update, data, cmd)
        return data, path.reshape(TICKS, 4)

    return advance


def _vector(value, size):
    value = np.asarray(value, dtype=np.float32)
    if value.shape != (size,) or not np.isfinite(value).all():
        raise ValueError(f"Expected a finite vector of shape ({size},)")
    return value


class Flight:
    """One persistent CF21B. Positions are in meters, yaw increases CCW from +X."""

    def __init__(self, device: str = "gpu"):
        with jax.default_device(jax.devices(device)[0]):
            self.sim = Sim(
                drone=Drone.cf21B_500,
                control=Control.state,
                dynamics=Dynamics.first_principles,
                freq=PHYSICS_HZ,
                state_freq=CONTROL_HZ,
                attitude_freq=PHYSICS_HZ,
                body_rate_freq=PHYSICS_HZ,
                force_torque_freq=PHYSICS_HZ,
                fused_mjx_model=False,
                device=device,
            )
        self._advance = _build_step(self.sim)
        self._height = None

    def reset(self, pose) -> np.ndarray:
        """Start level at hover RPM, clearing the clock, integrators and command buffers."""
        pose = _vector(pose, 4)
        if pose[2] <= 0:
            raise ValueError("Map the scene floor to z=0 before resetting flight")
        self.sim.reset()
        data = self.sim.data
        params = data.params
        nominal = jax.device_put(pose, self.sim.device)
        half = nominal[3] / 2
        quat = jnp.array([0.0, 0.0, jnp.sin(half), jnp.cos(half)])
        force = -params.mass * params.gravity_vec[2] / 4
        rpm = motor_force2rotor_vel(force, params.rpm2thrust)
        states = data.states.replace(
            pos=nominal[None, None, :3],
            quat=quat[None, None, :],
            rotor_vel=jnp.broadcast_to(rpm, data.states.rotor_vel.shape),
        )
        # Match the simulator's mass and the PWM↔N conversion. The firmware defaults
        # are biased on the CF21B_500 and drift in height even from hover RPM.
        ctrl = data.controls.state
        calibration = dict(ctrl.params)
        calibration["mass"] = params.mass[0]
        calibration["mass_thrust"] = calibration["pwm_max"] / (4 * calibration["thrust_max"])
        controls = data.controls.replace(state=ctrl.replace(params=calibration))
        self.sim.data = data.replace(states=states, controls=controls)
        self._height = nominal[2]
        return np.asarray(_pose(self.sim.data))

    def step(self, action) -> np.ndarray:
        """Execute [forward_m, right_m, clockwise_rad] and return 125 actual XYZ/yaw poses."""
        if self._height is None:
            raise RuntimeError("Flight.reset(pose) must precede step()")
        action = jax.device_put(_vector(action, 3), self.sim.device)
        data, trace = self._advance(self.sim.data, action, self._height)
        trace = np.asarray(trace)
        if not np.isfinite(trace).all():
            raise FloatingPointError("Non-finite Crazyflow trajectory")
        self.sim.data = data
        return trace
