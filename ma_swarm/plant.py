"""500 Hz CF21B, using the same pipeline as Sim.step without a rendering context."""

import jax
import jax.numpy as jnp

from crazyflow.control import Control
from crazyflow.control.transform import motor_force2rotor_vel
from crazyflow.drones import Drone
from crazyflow.dynamics import Dynamics
from crazyflow.sim.data import SimControls, SimCore, SimData, SimParams, SimState
from crazyflow.sim.functional import state_control
from crazyflow.sim.integration import Integrator
from crazyflow.sim.sim import (
    build_control_fns,
    clip_floor_pos,
    clip_rotor_vel_cmd,
    increment_steps,
    rotor_vel_limits,
    select_dynamics_fn,
    select_integrate_fn,
)

DRONE = Drone.cf21B_500
PHYSICS = Dynamics.first_principles
LIMITS = rotor_vel_limits(PHYSICS, DRONE)
CONTROLS = tuple(fn for _, fn in build_control_fns(Control.state, PHYSICS))
INTEGRATE = select_integrate_fn(Integrator.euler, select_dynamics_fn(PHYSICS))
TICKS = 100


def initial(start, wind):
    n, k = start.shape[:2]
    params = SimParams.create(PHYSICS, DRONE, None)
    state = SimState.create(n, k, None)
    pos = jnp.concatenate([start, jnp.ones_like(start[..., :1])], -1)
    rpm = motor_force2rotor_vel(-params.gravity_vec[2] * params.mass / 4, params.rpm2thrust)
    state = state.replace(
        pos=pos,
        rotor_vel=jnp.broadcast_to(rpm, state.rotor_vel.shape),
        force=params.mass * state.force.at[..., :2].set(wind),
    )
    return SimData(
        states=state,
        params=params,
        controls=SimControls.create(n, k, Control.state, DRONE, 100, 500, 500, 500, None),
        core=SimCore.create(500, n, k, list(range(k)), 0, None),
    )


def command(d, u):
    cmd = jnp.zeros((*u.shape[:-1], 16))
    cmd = cmd.at[..., :2].set(d.states.pos[..., :2] + 0.085 * u)
    return cmd.at[..., 2].set(1).at[..., 3:5].set(u).at[..., 12].set(1)


def tick(data, _):
    for fn in CONTROLS:
        data = fn(data)
    data = clip_rotor_vel_cmd(data, *LIMITS, dynamics=PHYSICS)
    return increment_steps(clip_floor_pos(INTEGRATE(data))), None


def step(d, u):
    return jax.lax.scan(tick, state_control(d, command(d, u)), None, length=TICKS)[0]


def vector(d):
    s = d.states
    return jnp.concatenate(
        [
            s.pos[..., :2],
            s.vel[..., :2],
            s.quat[..., :2] * 10,
            s.ang_vel[..., :2] * 0.5,
            d.controls.state.pos_err_i[..., :2] * 20,
        ],
        -1,
    )


def flight_state(d):
    return jnp.concatenate(
        [vector(d), (d.states.pos[..., 2:] - 1) * 10, d.states.vel[..., 2:] * 3], -1
    )
