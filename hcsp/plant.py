"""Crazyflow's CF21B full rotor model and a tilt/collective controller.

State order is pos, xyzw quaternion, linear velocity, body rates, four RPM.
The angular controller uses measured rotor torque feedback as in the
dani_aerial_cinematography branch, adapted to 500 Hz and tilt commands.
"""

import jax
import jax.numpy as j
import numpy as np
from jax.scipy.spatial.transform import Rotation

from crazyflow.calibration import load_calibration
from crazyflow.control.transform import motor_force2rotor_vel
from crazyflow.dynamics.first_principles import dynamics
from crazyflow.sim.integration import _integrate

H = 0.002
DT = 0.01
SUBSTEPS = 5


def load_vehicle(path="config/vehicle.toml", controller_path="config/controller.toml"):
    raw, controller = load_calibration(path, controller_path)
    raw["mixer"] = controller["force_torque"]
    raw["J_inv"] = np.linalg.inv(raw["J"])
    return jax.tree.map(
        lambda v: j.asarray(v, j.float32), raw, is_leaf=lambda v: isinstance(v, list)
    )


def initialize(p, pos, rpy, vel, rates):
    motors = motor_force2rotor_vel(
        j.full((*pos.shape[:-1], 4), p["mass"] * 9.81 / 4), p["rpm2thrust"]
    )
    return j.concatenate((pos, Rotation.from_euler("xyz", rpy).as_quat(), vel, rates, motors), -1)


def axes(x):
    return Rotation.from_quat(x[..., 3:7]).as_matrix()


def motor_forces(p, x):
    m = x[..., 13:]
    a, b, c = j.moveaxis(p["rpm2thrust"], -1, 0)
    return a + (b + c * m) * m


def allocate(p, x, u):
    """Track body z (free yaw) and collective acceleration, respecting motor limits."""
    w = x[..., 10:13]
    r = axes(x)
    dx, dy, _ = j.moveaxis((r.mT @ u[..., :3, None])[..., 0], -1, 0)
    err = j.stack((-dy, dx, j.zeros_like(dx)), -1)
    f = motor_forces(p, x)
    mixer = p["mixer"]
    mix = mixer["mixing_matrix"]
    open_loop = (f @ mix.T) * j.array([1.0, 1.0, 0.0]) * mixer["L"]
    alpha = err * 2020 - w * j.array([175.0, 175.0, 24.0])
    torque = alpha @ p["J"].T + j.cross(w, w @ p["J"].T) - 4.6 * open_loop
    lever = j.array([mixer["L"], mixer["L"], mixer["thrust2torque"]])
    delta = (torque / lever) @ mix / 4
    lo, hi = mixer["thrust_min"], mixer["thrust_max"]
    cap = 0.13 * (hi - lo)
    base = j.clip(
        u[..., 3:4] * p["mass"] / 4,
        lo + j.minimum(-delta.min(-1, keepdims=True), cap),
        hi - j.minimum(delta.max(-1, keepdims=True), cap),
    )
    room = j.where(delta > 0, hi - base, base - lo)
    scale = (j.abs(delta) / j.maximum(room, 1e-6)).max(-1, keepdims=True)
    cmd = j.clip(base + delta / j.maximum(1.0, scale), lo, hi)
    return motor_force2rotor_vel(cmd, mixer["rpm2thrust"])


def tick(p, domain, x, u):
    """One official Euler step, including rotor inertia and drag. Domain has five entries."""
    mass = p["mass"] * domain[..., :1]
    physical = {k: v for k, v in p.items() if k not in ("thrust_min", "thrust_max", "mixer")}
    physical.update(mass=mass, rotor_dyn_coef=p["rotor_dyn_coef"] * domain[..., 1:2, None])
    pos, q, v, w, rpm = x[..., :3], x[..., 3:7], x[..., 7:10], x[..., 10:13], x[..., 13:]
    dp, _, dv, dw, dm = dynamics(
        pos, q, v, w, allocate(p, x, u), rpm, dist_f=mass * domain[..., 2:], **physical
    )
    return j.concatenate(_integrate(pos, q, v, w, rpm, dp, w, dv, dw, dm, H), -1)


def advance(p, domain, x, u):
    return jax.lax.fori_loop(0, SUBSTEPS, lambda _, state: tick(p, domain, state, u), x)
