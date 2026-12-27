"""500 Hz native Crazyflow dynamics and firmware-style CTBR control."""

from typing import NamedTuple

import jax
import jax.numpy as j
from jax.scipy.spatial.transform import Rotation

from crazyflow.calibration import load_calibration
from crazyflow.control.mellinger import body_rate2force_torque, force_torque2rotor_vel
from crazyflow.control.transform import motor_force2rotor_vel
from crazyflow.dynamics.first_principles import dynamics
from crazyflow.sim.integration import _integrate


class Drone(NamedTuple):
    pos: jax.Array
    quat: jax.Array
    vel: jax.Array
    omega: jax.Array
    rpm: jax.Array
    prev: jax.Array
    integral: jax.Array
    command: jax.Array


def setup(vehicle="config/vehicle.toml", controller="config/controller.toml"):
    p, c = load_calibration(vehicle, controller)
    p = {k: j.asarray(v) for k, v in p.items()}
    p["J_inv"] = j.linalg.inv(p["J"])
    return p, {k: {a: j.asarray(b) for a, b in v.items()} for k, v in c.items()}


def initial(p, rpy):
    zero = j.zeros_like(rpy)
    pos = zero.at[:, 2].set(1.0)
    q = Rotation.from_euler("xyz", rpy).as_quat()
    hover = p["mass"] * 9.81
    cmd = j.concatenate((zero, j.full_like(zero[:, :1], hover)), 1)
    rpm = motor_force2rotor_vel(j.full_like(q, hover / 4), p["rpm2thrust"])
    return Drone(pos, q, zero, zero, rpm, zero, zero, cmd)


def integrate(model, drone, cmd, factors, wind, ticks):
    p, c = model
    mass, drag, response = j.split(factors, 3, axis=-1)
    args = {k: v for k, v in p.items() if k not in ("thrust_max", "thrust_min")}
    args.update(
        mass=p["mass"] * mass,
        drag_matrix=p["drag_matrix"] * drag[..., None],
        rotor_dyn_coef=response[..., None] * p["rotor_dyn_coef"],
    )
    limit = motor_force2rotor_vel(p["thrust_max"], p["rpm2thrust"])

    def physics(x, _):
        f, mom, i = body_rate2force_torque(
            x.quat, x.omega, cmd, x.prev, x.command, x.integral, **c["attitude"]
        )
        desired = force_torque2rotor_vel(f, mom, **c["force_torque"])
        dx, _, dv, dw, dr = dynamics(
            x.pos,
            x.quat,
            x.vel,
            x.omega,
            j.clip(desired, 0, limit),
            x.rpm,
            dist_f=wind * args["mass"],
            **args,
        )
        y = _integrate(x.pos, x.quat, x.vel, x.omega, x.rpm, dx, x.omega, dv, dw, dr, 0.002)
        return Drone(*y, x.omega, i, cmd), None

    return jax.lax.scan(physics, drone, None, length=ticks)[0]


def matrix(x):
    return Rotation.from_quat(x.quat).as_matrix()
