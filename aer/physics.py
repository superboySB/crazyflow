"""Batched Crazyflow attitude control with a 500 Hz trajectory for collision checks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

    from jax import Array

    from crazyflow import Sim
    from crazyflow.sim.data import SimData

PHYSICS_HZ = 500
# cf21B_500, so_rpy. The fitted collective command gain converts Newton setpoints to force.
HOVER = 0.0434 * 9.81 / 0.9459441379738676


def _batch(array: np.ndarray, shape: tuple[int, int], name: str) -> np.ndarray:
    data = np.asarray(array, dtype=np.float32)
    if data.shape != shape or not np.isfinite(data).all():
        raise ValueError(f"Expected finite {name} of shape {shape}, received {data.shape}")
    return data


def _make_step(sim: Sim, ticks: int) -> Callable:
    import jax
    import jax.numpy as jnp

    from crazyflow.sim.functional import attitude_control

    integrate = sim.build_step_fn()

    def tick(data: SimData, _: None) -> tuple[SimData, Array]:
        data = integrate(data, n_steps=1)
        return data, data.states.pos[:, 0]

    @jax.jit
    def run(data: SimData, cmd: Array) -> tuple[SimData, Array, Array]:
        start = data.states.pos[:, 0]
        data = attitude_control(data, cmd[:, None])
        data, path = jax.lax.scan(tick, data, length=ticks)
        s = data.states
        # Crazyflow uses xyzw quaternions. Recover extrinsic xyz in the small-tilt envelope.
        x, y, z, w = s.quat[:, 0].T
        roll = jnp.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = jnp.arcsin(jnp.clip(2 * (w * y - z * x), -1, 1))
        yaw = jnp.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        rpy = jnp.stack((roll, pitch, yaw), axis=-1)
        state = jnp.concatenate((s.pos[:, 0], s.vel[:, 0], rpy, s.ang_vel[:, 0]), axis=-1)
        return data, state, jnp.concatenate((start[None], path))

    return run


class Flight:
    """Run independent CF21B worlds with Crazyflow's fitted second-order attitude dynamics.

    Each row of state contains world position and velocity (m and m/s), extrinsic
    xyz Euler angles (rad) and body angular velocity (rad/s). Commands are held
    constant until the next policy tick. The environment scores contact separately
    using the completed position trace, including the initial and final samples.
    """

    def __init__(self, initial: np.ndarray, hz: int = 20, device: str = "cpu") -> None:
        """Initialize one drone per world at a policy frequency dividing 500 Hz."""
        if not isinstance(hz, (int, np.integer)) or hz <= 0 or PHYSICS_HZ % hz:
            raise ValueError("Policy frequency must be a positive integer divisor of 500 Hz")
        initial = np.asarray(initial, dtype=np.float32)
        if initial.ndim != 2 or not len(initial):
            raise ValueError("Expected an initial state batch of shape (N, 12) with N >= 1")
        self.n = len(initial)
        _batch(initial, (self.n, 12), "initial state")
        self.hz = int(hz)
        self.ticks = PHYSICS_HZ // self.hz
        # Keep the constants importable in the standalone PyTorch training environment.
        import jax

        from crazyflow import Control, Drone, Dynamics, Sim

        with jax.default_device(jax.devices(device)[0]):
            self.sim = Sim(
                n_worlds=self.n,
                n_drones=1,
                drone=Drone.cf21B_500,
                dynamics=Dynamics.so_rpy,
                control=Control.attitude,
                freq=PHYSICS_HZ,
                attitude_freq=PHYSICS_HZ,
                device=device,
            )
        self._run = _make_step(self.sim, self.ticks)
        self.reset(initial)

    def reset(self, initial: np.ndarray) -> np.ndarray:
        """Restore every world, including its clock and command buffers."""
        import jax
        from scipy.spatial.transform import Rotation

        state = _batch(initial, (self.n, 12), "initial state").copy()
        quat = Rotation.from_euler("xyz", state[:, 6:9]).as_quat()
        self.sim.reset()
        data = self.sim.data
        values = jax.device_put(state[:, None], self.sim.device)
        states = data.states.replace(
            pos=values[..., :3],
            vel=values[..., 3:6],
            quat=jax.device_put(quat[:, None].astype(np.float32), self.sim.device),
            ang_vel=values[..., 9:12],
        )
        self.sim.data = data.replace(states=states)
        self.state = state
        self.trace = state[None, :, :3].copy()
        return self.state

    def step(self, command: np.ndarray) -> np.ndarray:
        """Apply [roll, pitch, absolute yaw, collective thrust] in radians and Newtons."""
        import jax

        action = _batch(command, (self.n, 4), "attitude command")
        cmd = jax.device_put(action, self.sim.device)
        data, state, trace = self._run(self.sim.data, cmd)
        self.state = np.asarray(state, dtype=np.float32)
        self.trace = np.asarray(trace, dtype=np.float32)
        if not np.isfinite(self.state).all() or not np.isfinite(self.trace).all():
            raise FloatingPointError("Crazyflow produced a non-finite trajectory")
        self.sim.data = data
        return self.state

    def close(self) -> None:
        """Release simulator resources."""
        self.sim.close()
