"""FlightBench eight-case task and high-level, route-conditioned velocity command."""

from typing import NamedTuple

import jax
import jax.numpy as j
import numpy as np
from jax.scipy.spatial.transform import Rotation

from . import maps, plant

LIMIT = 320
RADIUS = 0.15
GATE = 0.40
# x/y/z start offsets, velocity-independent disturbance acceleration (steady + gust),
# roll/pitch and yaw errors, relative mass perturbation.
DOMAINS = {
    "nominal": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "launch": (0.15, 0.0, 0.0, 0.09, 0.10, 0.0),
    "gust": (0.15, 0.55, 0.30, 0.09, 0.10, 0.025),
    "storm": (0.22, 1.05, 0.65, 0.11, 0.15, 0.055),
    "train": (0.16, 0.68, 0.40, 0.09, 0.12, 0.030),
}


class Flight(NamedTuple):
    body: plant.Body
    scene: jax.Array
    wind: jax.Array
    gust: jax.Array
    phase: jax.Array
    mass: jax.Array
    progress: jax.Array
    gate: jax.Array
    age: jax.Array
    previous: jax.Array


class Event(NamedTuple):
    reward: jax.Array
    done: jax.Array
    success: jax.Array
    crash: jax.Array
    timeout: jax.Array
    reached: jax.Array
    gap: jax.Array


def load(path=maps.DEFAULT):
    with np.load(path, allow_pickle=False) as data:
        return {k: j.asarray(data[k]) for k in data.files if not k.startswith(("raw", "polyline"))}


def reset(bank, model, scene, noise, domain):
    delta, wind, gust, tilt, dyaw, dm = DOMAINS[domain]
    pos = bank["start"][scene] + delta * noise[:, :3]
    rpy = j.column_stack([noise[:, 3:5] * tilt, bank["yaw"][scene] + noise[:, 5] * dyaw])
    b = plant.hover(pos, rpy, model[0])
    zeros = j.zeros_like(scene)
    scale = j.array([1.0, 1.0, 0.30])
    return Flight(
        b,
        scene,
        wind * scale * noise[:, 6:9],
        gust * scale * noise[:, 9:12],
        noise[:, 12:13] * j.pi,
        1.0 + dm * noise[:, 13:14],
        zeros.astype(j.float32),
        zeros,
        zeros,
        j.zeros((len(scene), 4)),
    )


def spawn(bank, model, key, size, domain="train"):
    noise = jax.random.uniform(key, (size, 14), minval=-1.0, maxval=1.0)
    return reset(bank, model, j.arange(size) % len(bank["sid"]), noise, domain)


def norm(x):
    return j.sqrt(j.maximum(1e-12, (x * x).sum(-1)))


def dot(a, b):
    return (a * b).sum(-1)


def field(bank, scene, pos):
    """Trilinear distance to the surface at (..., batch, 3) query points."""
    sid = bank["sid"][scene]
    q = (pos - bank["bounds"][sid, 0]) * 10
    i = j.clip(j.floor(q).astype(j.int32), 0, j.array(maps.SDF_SHAPE) - 2)
    w = j.clip(q - i, 0, 1)
    table = bank["field"]

    def v(dx, dy, dz):
        return table[sid, i[..., 0] + dx, i[..., 1] + dy, i[..., 2] + dz].astype(j.float32)

    def interp(a, b, k):
        return a + (b - a) * w[..., k]

    def line(dx, dy):
        return interp(v(dx, dy, 0), v(dx, dy, 1), 2)

    return 0.01 * interp(interp(line(0, 0), line(0, 1), 1), interp(line(1, 0), line(1, 1), 1), 0)


def guide(bank, scene, distance):
    t = j.clip(distance / maps.DS, 0, maps.NS - 2)
    i = t.astype(j.int32)
    a = bank["guide"][scene, i]
    b = bank["guide"][scene, i + 1]
    return a + (t - i)[..., None] * (b - a)


def project(bank, scene, last, pos):
    """Project to the local polyline while excluding unrelated segments at crossings."""
    t = j.clip(last / maps.DS, 0, maps.NS - 2).astype(j.int32)
    ids = j.clip(t + j.arange(-7, 12)[:, None], 0, maps.NS - 2)
    pts = bank["guide"][scene, ids, :3]
    dist = ((pts - pos) ** 2).sum(-1)
    idx = j.argmin(dist, axis=0)
    n = j.arange(len(t))
    nearest = ids[idx, n]
    tangent = bank["guide"][scene, nearest, 3:6]
    delta = dot(pos - pts[idx, n], tangent)
    return j.clip(nearest * maps.DS + delta, 0, bank["length"][scene])


def frame(t):
    side = j.stack((-t[:, 1], t[:, 0], j.zeros_like(t[:, 0])), axis=1)
    side = side / norm(side)[:, None]
    return j.stack((t, side, j.cross(t, side)), axis=1)


def orient(x, axes):
    return (axes @ x[..., None])[..., 0]


def rays(bank, flight):
    """Forward, body-fixed 9 x 5 range camera. Ray march the surface field to 4 m."""
    y, z = j.meshgrid(j.linspace(-1.0, 1.0, 9), j.linspace(-0.7673, 0.7673, 5))
    d = j.stack([j.ones_like(y), y, z], -1).reshape(-1, 3)
    d = d / norm(d)[:, None]
    b = flight.body
    rays = (Rotation.from_quat(b.quat).as_matrix()[None] @ d[:, None, :, None])[..., 0]
    ids = bank["sid"][flight.scene]
    start = bank["bounds"][ids, 0]

    def step(_, depth):
        loc = b.pos + depth[..., None] * rays
        idx = j.clip(j.rint((loc - start) * 10.0).astype(j.int32), 0, j.array(maps.SDF_SHAPE) - 1)
        gap = 0.01 * bank["field"][ids, idx[..., 0], idx[..., 1], idx[..., 2]]
        return j.minimum(4.0, depth + j.where(gap < 0.095, 0.0, j.maximum(0.045, gap - 0.08)))

    depths = jax.lax.fori_loop(0, 9, step, j.full(rays.shape[:-1], 0.08))
    return depths.T / 2.0 - 1.0


def observe(bank, f, mode):
    b = f.body
    a = guide(bank, f.scene, f.progress)
    axes = frame(a[:, 3:6])
    attitude = Rotation.from_quat(b.quat).as_matrix()
    matrix = axes @ attitude
    state = [
        orient(b.pos - a[:, :3], axes) * 2,
        orient(b.vel, axes) / 4,
        b.omega * 0.35,
        matrix.reshape(-1, 9),
        axes[:, :, 2],
        j.minimum(1.0, (bank["length"][f.scene] - f.progress)[:, None] / 6.0),
        f.previous,
    ]
    ahead = j.array([0.3, 0.6, 1.0, 1.6, 2.4, 3.5, 5.0, 7.0])[:, None]
    path = guide(bank, f.scene, f.progress + ahead)
    direction = orient(path[..., 3:6], axes).transpose(1, 0, 2)
    state.extend([direction.reshape(len(f.scene), -1), path[..., 9].T / 1.5])
    if mode == "depth":
        state.append(rays(bank, f))
    return j.concatenate(state, axis=-1)


def command(bank, model, f, act):
    """Map speed, cross-track and heading actions to the Crazyflow RPY/thrust interface."""
    b = f.body
    now = guide(bank, f.scene, f.progress)
    axes = frame(now[:, 3:6])
    speed = 3.50 + 3.0 * act[:, 0]
    lead = guide(bank, f.scene, f.progress + 0.15 * norm(b.vel))
    # Anticipate the rotor delay when setting the lateral acceleration.
    offset = 0.30 * (axes[:, 1] * act[:, 1:2] + axes[:, 2] * act[:, 2:3])
    error = now[:, :3] - b.pos
    tangent = axes[:, 0]
    normal = error - dot(error, tangent)[:, None] * tangent
    along = dot(b.vel, tangent)
    ff = lead[:, 6:9] * j.clip(along[:, None], 0, 4.5) ** 2
    ff = j.clip(ff, -5.0, 5.0)
    desired = speed[:, None] * tangent
    acc = (normal + offset) * j.array([8.0, 8.0, 12.0]) + (desired - b.vel) * j.array(
        [3.3, 3.3, 4.7]
    )
    acc = acc + b.vel * j.array([0.50, 0.50, 0.57]) + ff
    direction = guide(bank, f.scene, f.progress + 0.75)[:, 3:6]
    yaw = j.arctan2(direction[:, 1], direction[:, 0]) + 0.22 * act[:, 3]
    return acceleration_to_cmd(model, acc, yaw)


def acceleration_to_cmd(model, acc, yaw):
    h = acc[:, :2]
    h = h * j.minimum(1.0, 6.2 / norm(h))[:, None]
    z = 9.81 + j.clip(acc[:, 2], -4.0, 4.0)
    x = j.cos(yaw) * h[:, 0] + j.sin(yaw) * h[:, 1]
    y = -j.sin(yaw) * h[:, 0] + j.cos(yaw) * h[:, 1]
    roll = j.arctan2(-y, j.sqrt(x * x + z * z))
    pitch = j.arctan2(x, z)
    thrust = model[0]["mass"] * j.sqrt(x * x + y * y + z * z)
    return j.stack((roll, pitch, yaw, thrust), -1)


def transition(bank, model, f, act, record=False, explicit=None):
    cmd = command(bank, model, f, act) if explicit is None else explicit
    wind = f.wind + f.gust * j.sin(f.phase + f.age[:, None] * (plant.DT * 2.1))
    b, trace = plant.advance(model, f.body, cmd, f.mass, wind, record)
    pos = trace[0] if record else trace
    progress = project(bank, f.scene, f.progress, b.pos)
    ref = guide(bank, f.scene, progress)
    dist = norm(b.pos - ref[:, :3])
    # The fast training and validation checks use 50 Hz samples. The test protocol
    # independently checks every 2 ms position against the unmodified point cloud.
    samples = pos[9::10]
    gap = j.min(field(bank, f.scene, samples), axis=0)
    lo, hi = bank["bounds"][bank["sid"][f.scene]].transpose(1, 0, 2)
    bounds = j.any((samples < lo + RADIUS) | (samples > hi - RADIUS), axis=(0, 2))
    crash = (gap < RADIUS) | bounds
    target = bank["gates"][f.scene, j.minimum(f.gate, 3)]
    gate_d = norm(samples - target).min(0)
    reached = gate_d < GATE
    gate = f.gate + reached.astype(j.int32)
    success = (gate >= bank["n_gates"][f.scene]) & ~crash
    timeout = (f.age + 1 >= LIMIT) | (dist > 1.55)
    done = success | crash | timeout
    bonus = reached * j.exp(-gate_d / GATE)
    reward = (
        2.0 * (progress - f.progress)
        + 1.5 * bonus
        + 4.0 * success
        - 10.0 * crash
        - 4.0 * timeout
        - 0.12
        - 0.35 * dist**2
        - 0.012 * norm(b.omega)
        - 1.4 * j.maximum(0.40 - gap, 0.0)
        - 0.02 * ((act - f.previous) ** 2).sum(-1)
    )
    event = Event(reward, done, success, crash, timeout, reached, gap)
    new = Flight(b, f.scene, f.wind, f.gust, f.phase, f.mass, progress, gate, f.age + 1, act)
    if record:
        return new, (event, trace, cmd)
    return new, event
