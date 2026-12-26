"""Crazyflow cf21B_500 kernels with a frictionless, massless racket fixed to the body."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.scipy.spatial.transform import Rotation

from crazyflow.calibration import load_calibration
from crazyflow.control.mellinger import body_rate2force_torque, force_torque2rotor_vel
from crazyflow.control.transform import motor_force2rotor_vel
from crazyflow.dynamics.first_principles import dynamics
from crazyflow.sim.integration import _integrate

DT = 0.02
SUBSTEPS = 10
G = 9.81
RACKET = 0.05
OFFSET = 0.055
RADIUS = 0.04
DIST = OFFSET + RADIUS
LIGHT = 0.00472
ORIGINAL = 0.0472


class World(NamedTuple):
    pos: jax.Array
    quat: jax.Array
    vel: jax.Array
    omega: jax.Array
    rpm: jax.Array
    prev_w: jax.Array
    integral: jax.Array
    prev_cmd: jax.Array
    ball: jax.Array
    speed: jax.Array


def model_params(vehicle="config/vehicle.toml", controller="config/controller.toml"):
    physical, control = load_calibration(vehicle, controller)
    return dict(physical=physical, control=control)


def setup(model):
    physical, control = (
        {k: jnp.asarray(v) for k, v in model["physical"].items()},
        {k: {a: jnp.asarray(b) for a, b in v.items()} for k, v in model["control"].items()},
    )
    physical["J_inv"] = jnp.linalg.inv(physical["J"])
    return physical, control


def initialize(pos, ball, speed, physical):
    zeros = jnp.zeros_like(pos)
    quat = jnp.concatenate([zeros, jnp.ones_like(pos[:, :1])], -1)
    hover = physical["mass"] * G
    start = jnp.concatenate([zeros, jnp.full_like(pos[:, :1], hover)], -1)
    rpm = motor_force2rotor_vel(jnp.full_like(quat, hover / 4), physical["rpm2thrust"])
    return World(pos, quat, zeros, zeros, rpm, zeros, zeros, start, ball, speed)


def disk(pos, quat, ball):
    matrix = Rotation.from_quat(quat).as_matrix()
    normal = matrix[..., 2]
    d = ball - pos
    height = jnp.sum(d * normal, axis=-1, keepdims=True)
    radial = d - normal * height
    radius2 = (radial**2).sum(axis=-1, keepdims=True)
    return matrix, normal, height, radial, radius2


def impact(w, physical, mass, restitution, previous_height):
    """Apply equal-and-opposite impulse and torque, including contact-point velocity."""
    matrix, n, h, radial, radius2 = disk(w.pos, w.quat, w.ball)
    body = (matrix.mT @ radial[..., None])[..., 0]
    arm = jnp.stack((body[:, 1], -body[:, 0], jnp.zeros_like(body[:, 0])), -1)
    dw = (physical["J_inv"] @ arm[..., None])[..., 0]
    vn = ((w.speed - w.vel) * n - w.omega * arm).sum(axis=-1, keepdims=True)
    inverse = 1 / mass + 1 / physical["mass"] + (arm * dw).sum(axis=-1, keepdims=True)
    hit = (previous_height > DIST) & (h <= DIST) & (radius2 <= RACKET**2) & (vn < 0)
    impulse = jnp.where(hit, -(1 + restitution) * vn / inverse, 0.0)
    # Split depenetration between the moving bodies, preserving their centre of mass.
    correction = jnp.where(hit, (DIST - h) / (mass + physical["mass"]), 0.0) * n
    return w._replace(
        ball=w.ball + physical["mass"] * correction,
        pos=w.pos - mass * correction,
        speed=w.speed + n * impulse / mass,
        vel=w.vel - n * impulse / physical["mass"],
        omega=w.omega - dw * impulse,
    ), hit[:, 0]


def advance(world, cmd, physical, control, wind, contact=None):
    d = DT / SUBSTEPS
    p = {k: v for k, v in physical.items() if k not in ("thrust_min", "thrust_max")}
    limit = motor_force2rotor_vel(physical["thrust_max"], physical["rpm2thrust"])
    gravity = jnp.array([0.0, 0.0, -G])

    def step(w, _):
        force, torque, integral = body_rate2force_torque(
            w.quat, w.omega, cmd, w.prev_w, w.prev_cmd, w.integral, **control["attitude"]
        )
        target = force_torque2rotor_vel(force, torque, **control["force_torque"])
        dx, _, dv, dw, dr = dynamics(
            w.pos,
            w.quat,
            w.vel,
            w.omega,
            jnp.clip(target, 0.0, limit),
            w.rpm,
            dist_f=wind * p["mass"],
            **p,
        )
        pos, quat, vel, omega, rpm = _integrate(
            w.pos, w.quat, w.vel, w.omega, w.rpm, dx, w.omega, dv, dw, dr, d
        )
        new = World(
            pos,
            quat,
            vel,
            omega,
            rpm,
            w.omega,
            integral,
            cmd,
            w.ball + d * (w.speed + 0.5 * d * gravity),
            w.speed + d * gravity,
        )
        if contact is not None:
            height = disk(w.pos, w.quat, w.ball)[2]
            return impact(new, physical, *contact, height)
        return new, None

    next_world, hits = jax.lax.scan(step, world, None, length=SUBSTEPS)
    return next_world if contact is None else (next_world, hits.sum(axis=0))
