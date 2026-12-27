"""Crazyflow first-principles body, native motor dynamics and Mellinger rate loop."""

from typing import NamedTuple

import jax
import jax.numpy as j
from jax.scipy.spatial.transform import Rotation

from crazyflow.calibration import load_calibration
from crazyflow.control.mellinger import body_rate2force_torque, force_torque2rotor_vel
from crazyflow.control.transform import motor_force2rotor_vel
from crazyflow.dynamics.first_principles import dynamics
from crazyflow.sim.integration import _integrate


class Body(NamedTuple):
    pos: jax.Array
    quat: jax.Array
    vel: jax.Array
    omega: jax.Array
    rpm: jax.Array


class Rate(NamedTuple):
    prev: jax.Array
    integral: jax.Array
    command: jax.Array


def load(model_params="config/vehicle.toml", controller_params="config/controller.toml"):
    p, c = load_calibration(model_params, controller_params)
    p = {k: j.asarray(v) for k, v in p.items()}
    p["J_inv"] = j.linalg.inv(p["J"])
    return p, {k: {a: j.asarray(b) for a, b in v.items()} for k, v in c.items()}


def speed(p, f):
    return motor_force2rotor_vel(f, p["rpm2thrust"])


def limits(p):
    return speed(p, p["thrust_min"]), speed(p, p["thrust_max"])


def rpm(p, action):
    lower, upper = limits(p)
    return lower + (upper - lower) * 0.5 * (j.clip(action, -1, 1) + 1)


def action(p, cmd):
    lower, upper = limits(p)
    return 2 * (cmd - lower) / (upper - lower) - 1


def initial(p, offset, rpy):
    q = Rotation.from_euler("xyz", rpy).as_quat()
    hover = speed(p, j.full_like(q, p["mass"] * 9.81 / 4))
    z = j.zeros_like(offset)
    cmd = j.concatenate((z, j.full_like(z[:, :1], p["mass"] * 9.81)), axis=-1)
    return Body(offset + j.asarray([0.0, 0.0, 1.0]), q, z, z, hover), Rate(z, z, cmd)


def attitude(x):
    return Rotation.from_quat(x.quat).as_matrix()


def physical(p, factors):
    # Per-world mass, drag and rising/falling bandwidth multipliers.
    mass, drag, up, down = j.split(factors, 4, -1)
    coeff = j.concatenate((up, up, down, down), -1)
    args = {k: v for k, v in p.items() if k not in ("thrust_min", "thrust_max")}
    args.update(
        mass=p["mass"] * mass,
        drag_matrix=p["drag_matrix"] * drag[..., None],
        rotor_dyn_coef=coeff[:, None, :] * p["rotor_dyn_coef"],
    )
    return args


def substep(args, x, cmd, accel, dt):
    # Same four mechanical RPM inputs as Sim.rotor_vel_control; no motor bypass.
    dx, _, dv, dw, dr = dynamics(
        x.pos, x.quat, x.vel, x.omega, cmd, x.rpm, dist_f=accel * args["mass"], **args
    )
    return Body(*_integrate(x.pos, x.quat, x.vel, x.omega, x.rpm, dx, x.omega, dv, dw, dr, dt))


def advance(args, x, cmd, accel, ticks=5, rate=500):
    def step(body, _):
        return substep(args, body, cmd, accel, 1 / rate), None

    return jax.lax.scan(step, x, None, length=ticks)[0]


CTBR_DEFAULT = (22.0, 6.5, 22.0, 6.5, 0.48, 13.0, 6.8, 2.0)


def ctbr(p, body, target, gains=None):
    # The current-reference feedback law uses the same errors as RAPTOR.
    # No preview, true wind or true mass enters it.
    rot = attitude(body)
    delta = j.clip(target[..., :3] - body.pos, -0.5, 0.5)
    v = j.clip(target[..., 3:] - body.vel, -1, 1)
    kp, kd, pz, dz, ff, tilt, level, yaw = j.moveaxis(
        j.asarray(CTBR_DEFAULT if gains is None else gains), -1, 0
    )
    acc = (
        j.stack((kp, kp, pz), -1) * delta + j.stack((kd, kd, dz), -1) * v + ff[..., None] * body.vel
    )
    acc = j.clip(acc, -10.0, 10.0).at[:, 2].add(9.81)
    desired = acc / j.maximum(1e-5, j.linalg.norm(acc, axis=-1, keepdims=True))
    local = j.einsum("bji,bj->bi", rot, desired)
    wx = -tilt * local[:, 1] + level * rot[:, 2, 1]
    wy = tilt * local[:, 0] - level * rot[:, 2, 0]
    wz = -yaw * j.arctan2(rot[:, 1, 0], rot[:, 0, 0])
    thrust = acc[:, 2] / j.maximum(0.68, rot[:, 2, 2])
    rates = j.clip(j.stack((wx, wy, wz), 1), -j.array([8.0, 8.0, 2.0]), j.array([8.0, 8.0, 2.0]))
    return j.concatenate((rates, j.clip(thrust, 2.81, 16.81)[:, None] * p["mass"]), -1)


def mix(c, rate, measured, cmd, hz):
    f, t, integral = body_rate2force_torque(
        measured.quat,
        measured.omega,
        cmd,
        rate.prev,
        rate.command,
        rate.integral,
        ctrl_freq=hz,
        **c["attitude"],
    )
    desired = force_torque2rotor_vel(f, t, **c["force_torque"])
    return desired, Rate(measured.omega, integral, cmd)
