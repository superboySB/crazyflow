"""Replay the recorded motor cascade at 500 Hz for the paired PEAR flight movie.

This is the single-flight variant of aer-jepa 12fc913. Only scan outputs
differ from scale_nav.flight._build_step. Replay checks every 4 Hz boundary.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from crazyflow.sim.functional import state_control
from scale_nav.flight import CONTROL_HZ, PHYSICS_HZ, POLICY_HZ, TICKS, UPDATES, Flight, _pose
from scale_nav.rollout import first_contact, xz

if TYPE_CHECKING:
    from crazyflow.sim.data import SimData

# Packed row: requested xyz Euler angles and total thrust, actual angles and
# rotor thrust, position and velocity (world), body rates, four rotor speeds.
# Degrees, N, m, m/s, deg/s, RPM. Positive absolute yaw is counterclockwise.
DIGITS = (3, 3, 3, 5, 3, 3, 3, 5, 4, 4, 4, 4, 4, 4, 2, 2, 2, 0, 0, 0, 0)


def _state(data: SimData) -> jax.Array:
    s = data.states
    return jnp.concatenate([x[0, 0] for x in (s.quat, s.pos, s.vel, s.ang_vel, s.rotor_vel)])


class Replay:
    """Use the same simulator and hover calibration as the evaluation environment."""

    def __init__(self, flight: Flight):
        self.flight = flight
        flight.reset([0.0, 0.0, 0.35, 0.0])
        template = flight.sim.data
        self.device = flight.sim.device
        self.hover = float(-template.params.mass[0] * template.params.gravity_vec[2])
        self.coeff = np.asarray(template.params.rpm2thrust).reshape(-1, 3)[0].astype(float)
        physics = flight.sim.build_step_fn()

        def tick(data: SimData, _: None) -> tuple:
            data = physics(data)
            return data, jnp.concatenate(
                [_pose(data), data.controls.attitude.cmd[0, 0], _state(data)]
            )

        def update(data: SimData, command: jax.Array) -> tuple:
            data = state_control(data, command[None, None, :])
            return jax.lax.scan(tick, data, length=PHYSICS_HZ // CONTROL_HZ)

        def advance(data: SimData, action: jax.Array, height: jax.Array) -> tuple:
            # Keep the setpoint construction in sync with scale_nav.flight._build_step
            # at 39ca5980. Only the scan outputs differ from the normal flight.
            x, y, _, yaw = _pose(data)
            fwd, right, cw = action
            c, s = jnp.cos(yaw), jnp.sin(yaw)
            delta = jnp.array([c * fwd + s * right, s * fwd - c * right, 0.0])
            velocity = delta * POLICY_HZ
            acceleration = -data.params.drag_matrix @ velocity / data.params.mass
            acceleration += 0.5 * POLICY_HZ * (velocity - data.states.vel[0, 0].at[2].set(0.0))
            phase = jnp.arange(UPDATES) / UPDATES
            pos = jnp.array([x, y, height]) + phase[:, None] * delta
            angle = (yaw - cw * (phase + 0.5 / UPDATES)) / 2
            cmd = jnp.zeros((UPDATES, 16), dtype=pos.dtype)
            cmd = cmd.at[:, :3].set(pos).at[:, 3:6].set(velocity).at[:, 6:9].set(acceleration)
            cmd = cmd.at[:, 11].set(jnp.sin(angle)).at[:, 12].set(jnp.cos(angle))
            cmd = cmd.at[:, 15].set(-cw * POLICY_HZ)
            data, trace = jax.lax.scan(update, data, cmd)
            return data, trace.reshape(TICKS, -1)

        self.advance = jax.jit(advance)

    def trace(self, row: dict, mesh, fps: int) -> tuple:
        """Recover the whole trajectory and sample states at physical movie times."""
        start = self.flight.reset(row["poses"][0])
        data = self.flight.sim.data
        first = np.asarray(_state(data))
        stream = []
        hit = None
        for i, cmd in enumerate(row["commands"], 1):
            action = jax.device_put(np.asarray(cmd["issued_action3"], np.float32), self.device)
            data, sample = self.advance(data, action, self.flight._height)
            sample = np.array(sample)
            segment = np.vstack([start, sample[:, :4]])
            hit = mesh.first_collision(xz(segment))
            if hit != cmd["collision_tick"]:
                raise ValueError("Collision tick disagrees with the flight log")
            if hit is not None:
                if hit < 1 or i != len(row["commands"]):
                    raise ValueError("Unexpected early contact")
                sample = sample[:hit]
                sample[-1, :4], fraction = first_contact(mesh, segment[hit - 1], segment[hit])
                np.testing.assert_allclose(fraction, cmd["collision_tick_fraction"], atol=1e-5)
            start = sample[-1, :4]
            np.testing.assert_allclose(start, row["poses"][i], atol=3e-4, rtol=0)
            stream.append(sample)
        if (hit is not None) != (row["termination"] == "collision"):
            raise ValueError("Terminal collision disagreement")
        raw = np.concatenate(stream) if stream else np.empty((0, 25))
        path = np.vstack([row["poses"][0], raw[:, :4]])
        length = np.r_[0, np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1).cumsum()]
        np.testing.assert_allclose(length[-1], row["path_length_m"], atol=2e-3)
        states = np.vstack([first, raw[:, 8:]]).astype(float)
        elapsed = len(raw) / PHYSICS_HZ
        if hit is not None:
            frac = row["commands"][-1]["collision_tick_fraction"]
            if not 0 <= frac <= 1:
                raise ValueError("Invalid contact fraction")
            elapsed = (len(raw) - 1 + frac) / PHYSICS_HZ
            rotations = Rotation.from_quat(states[-2:, :4])
            states[-1, :4] = Slerp([0.0, 1.0], rotations)(frac).as_quat()
            states[-1, 4:] = states[-2, 4:] + frac * (states[-1, 4:] - states[-2, 4:])
        if abs(elapsed - row["elapsed_s"]) > 1e-6:
            raise ValueError("Timeline drift")
        end = len(raw)
        # Never round a pre-contact frame past a partial end tick.
        ticks = np.arange(int(np.ceil(elapsed * fps))) * PHYSICS_HZ / fps
        before = np.minimum(np.rint(ticks).astype(int), end - 1)
        sample = np.r_[before, end]
        times = np.r_[before / PHYSICS_HZ, elapsed]
        # State before step i and command applied over [i,i+1). If the model
        # stopped at reset, there was no command: HUD suppresses its display.
        cmd = raw[np.minimum(sample, end - 1), 4:8] if end else np.zeros((1, 4))
        state = states[sample]
        attitude = Rotation.from_quat(state[:, :4]).as_euler("xyz", degrees=True)
        rpm = state[:, 13:17]
        thrust = np.polynomial.polynomial.polyval(rpm, self.coeff).sum(1)
        values = np.c_[
            np.rad2deg(cmd[:, :3]),
            cmd[:, 3],
            attitude,
            thrust,
            state[:, 4:10],
            np.rad2deg(state[:, 10:13]),
            rpm,
        ]
        if not np.isfinite(values).all() or not np.isclose(thrust[0], self.hover, atol=1e-6):
            raise ValueError("Unphysical initial thrust or nonfinite state")
        display = np.stack([v.round(d) for v, d in zip(values.T, DIGITS, strict=True)], 1)
        return path[sample], times, length[sample], display.tolist()
