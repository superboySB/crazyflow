"""Batched Crazyflow attitude controller, 500 Hz first-principles CF21B and Euler step."""

from typing import NamedTuple

import jax
import jax.numpy as j
from jax.scipy.spatial.transform import Rotation

from crazyflow.calibration import load_calibration
from crazyflow.control.mellinger import attitude2force_torque, force_torque2rotor_vel
from crazyflow.control.transform import motor_force2rotor_vel
from crazyflow.dynamics.first_principles import dynamics
from crazyflow.sim.integration import _integrate

TICKS = 40
DT = TICKS / 500


class Body(NamedTuple):
    pos: jax.Array
    quat: jax.Array
    vel: jax.Array
    omega: jax.Array
    rpm: jax.Array
    old_w: jax.Array
    integral: jax.Array


def tables(vehicle="config/vehicle.toml", controller="config/controller.toml"):
    physical, control = load_calibration(vehicle, controller)
    return dict(physical=physical, control=control)


def setup(tables):
    p = {k: j.asarray(v) for k, v in tables["physical"].items()}
    p["J_inv"] = j.linalg.inv(p["J"])
    c = {
        k: {a: j.asarray(b) for a, b in section.items()} for k, section in tables["control"].items()
    }
    return p, c


def hover(pos, rpy, p):
    z = j.zeros_like(pos)
    quat = Rotation.from_euler("xyz", rpy).as_quat()
    rpm = motor_force2rotor_vel(j.full_like(quat, p["mass"] * 9.81 / 4), p["rpm2thrust"])
    return Body(pos, quat, z, z, rpm, z, z)


def advance(model, body, cmd, mass_scale, wind, record=False):
    p, c = model
    limit = motor_force2rotor_vel(p["thrust_max"], p["rpm2thrust"])
    params = {k: v for k, v in p.items() if k not in ("thrust_min", "thrust_max")}
    params["mass"] = params["mass"] * mass_scale

    # The sensitivity suite may hold the previous command for a fraction of
    # this period. The standard path still uses one command for all 40 ticks.
    def tick(b, scheduled):
        applied = cmd if scheduled is None else scheduled
        force, torque, integral = attitude2force_torque(
            b.quat, b.omega, applied, b.old_w, b.integral, **c["attitude"]
        )
        target = force_torque2rotor_vel(force, torque, **c["force_torque"])
        dx, _, dv, dw, dr = dynamics(
            b.pos,
            b.quat,
            b.vel,
            b.omega,
            j.clip(target, 0, limit),
            b.rpm,
            dist_f=wind * params["mass"],
            **params,
        )
        pos, quat, vel, omega, rpm = _integrate(
            b.pos, b.quat, b.vel, b.omega, b.rpm, dx, b.omega, dv, dw, dr, 1 / 500
        )
        new = Body(pos, quat, vel, omega, rpm, b.omega, integral)
        return new, (pos, quat, vel, dv) if record else pos

    return jax.lax.scan(tick, body, cmd if cmd.ndim == 3 else None, length=TICKS)
