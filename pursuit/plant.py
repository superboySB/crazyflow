"""cf21B_500 full plant adapted from dani 7285978, with HideAndSeek velocity cap."""

import jax
import jax.numpy as jnp
from jax.scipy.spatial.transform import Rotation

from crazyflow.control import Control
from crazyflow.control.transform import motor_force2rotor_vel
from crazyflow.drones import Drone
from crazyflow.dynamics import Dynamics
from crazyflow.dynamics.first_principles import Params
from crazyflow.sim import functional as F
from crazyflow.sim.data import SimControls, SimCore, SimData, SimState
from crazyflow.sim.integration import Integrator
from crazyflow.sim.sim import (
    build_control_fns,
    clip_floor_pos,
    clip_rotor_vel_cmd,
    increment_steps,
    select_dynamics_fn,
    select_integrate_fn,
)


def initialize(tables, pos, vel, rpy, variation, wind):
    """Instantiate worlds with persistent rotor/controller memory.

    Leading axes are [world, agent]. Wind is an additive acceleration in
    world axes and is converted to a force here.
    """
    physical, controller = jax.tree.map(
        jnp.asarray, tuple(tables), is_leaf=lambda x: isinstance(x, list)
    )
    physical["J_inv"] = jnp.linalg.inv(physical["J"])
    n, agents = pos.shape[:2]
    params = Params.create(Drone.cf21B_500, device=None)
    replacement = {}
    for name in params.__dict__:
        value = physical[name]
        if name in ("mass", "L", "prop_inertia"):
            value = jnp.atleast_1d(value)
        elif name in ("rpm2thrust", "rpm2torque", "rotor_dyn_coef"):
            value = jnp.atleast_2d(value)
        replacement[name] = value
    params = params.replace(**replacement)
    params = params.replace(
        mass=params.mass * variation[..., 0:1],
        rpm2thrust=params.rpm2thrust * variation[..., 1, None, None],
        rpm2torque=params.rpm2torque * variation[..., 1, None, None],
        rotor_dyn_coef=params.rotor_dyn_coef * variation[..., 2, None, None],
    )
    states = SimState.create(n, agents, device=None)
    hover = jnp.broadcast_to(physical["mass"] * -physical["gravity_vec"][2] / 4, (n, agents, 4))
    states = states.replace(
        pos=pos,
        quat=Rotation.from_euler("xyz", rpy).as_quat(),
        vel=vel,
        rotor_vel=motor_force2rotor_vel(hover, physical["rpm2thrust"]),
        force=params.mass * wind,
    )
    controls = SimControls.create(
        n, agents, Control.attitude, Drone.cf21B_500, 100, 500, 500, 500, None
    )
    controls = controls.replace(
        attitude=controls.attitude.replace(params=controller["attitude"]),
        force_torque=controls.force_torque.replace(params=controller["force_torque"]),
    )
    core = SimCore.create(500, n, agents, list(range(agents)), 0, None)
    return SimData(states=states, controls=controls, params=params, core=core)


def advance(data: SimData, cmd: jax.Array, physical, substeps=5, speed_cap=True) -> SimData:
    """Advance all official control and physics stages, preserving their memory."""
    data = F.attitude_control(data, cmd)
    stages = build_control_fns(Control.attitude, Dynamics.default)
    integrate = select_integrate_fn(Integrator.default, select_dynamics_fn(Dynamics.default))
    upper = motor_force2rotor_vel(
        jnp.asarray(physical["thrust_max"]), jnp.asarray(physical["rpm2thrust"])
    )

    def step(current: SimData, _: None) -> tuple[SimData, None]:
        for _, stage in stages:
            current = stage(current)
        current = clip_rotor_vel_cmd(current, lower=0.0, upper=upper, dynamics=Dynamics.default)
        current = increment_steps(clip_floor_pos(integrate(current)))
        if speed_cap:
            # cfg.rigid_props.max_linear_velocity = 1.0 in _design_scene.
            v = current.states.vel
            v = v * jax.lax.rsqrt(jnp.maximum(1.0, jnp.sum(v * v, -1, keepdims=True)))
            current = current.replace(states=current.states.replace(vel=v))
        return current, None

    data, _ = jax.lax.scan(step, data, None, length=substeps)
    return data.replace(core=data.core.replace(mjx_synced=False))
