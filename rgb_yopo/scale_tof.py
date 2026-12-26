"""ScaleNav four-view ToF policies on the shared Crazyflie rotor model.

JAX port of scale-nav 39ca598, including the progress-static deployment and
the paired BC and predictive JEPA guards. See docs/scale_tof.md for provenance.
"""

from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from crazyflow import physics as ph

from . import pilot, ranging

WEIGHT = Path("assets/rgb_yopo/compare/scale.npz")
PAIRED = WEIGHT.with_name("scale_jepa.npz")
BC = WEIGHT.with_name("scale_bc.npz")


def load(path):
    with np.load(path, allow_pickle=False) as arrays:
        return {key: jnp.asarray(arrays[key]) for key in arrays}


def _rays():
    # 65 degree diagonal field of view. Body axes FLU, sensor order F/R/B/L.
    offsets = (np.arange(8) - 3.5) * (np.tan(np.deg2rad(32.5)) / np.sqrt(2) / 4)
    u, v = np.meshgrid(offsets, offsets)
    one = np.ones_like(u)
    rays = np.stack([(one, -u, -v), (-u, -one, -v), (-one, u, -v), (u, one, -v)])
    rays = rays.transpose(0, 2, 3, 1).reshape(-1, 3)
    return (rays / np.linalg.norm(rays, axis=-1, keepdims=True)).astype("f")


RAYS = _rays()


def sense(boxes, pos, yaw):
    """Level rig. One Euclidean first-return ray per zone, 4 m maximum."""
    c, s = jnp.cos(yaw), jnp.sin(yaw)
    x, y, z = jnp.asarray(RAYS).T
    rays = jnp.stack((c * x - s * y, s * x + c * y, z), axis=-1)
    return ranging.cast(boxes, pos, rays, 4.0).reshape(4, 8, 8)


def track(point):
    """Obstacle-blind waypoint tracking. Forward/right metres, clockwise radians."""
    angle = jnp.arctan2(point[..., 1], jnp.maximum(point[..., 0], 0.02))
    speed = jnp.minimum(jnp.linalg.norm(point, axis=-1) * 0.30, 0.14)
    return jnp.stack(
        (
            speed * jax.nn.relu(jnp.cos(angle)),
            jnp.clip(0.55 * speed * jnp.sin(angle), -0.05, 0.05),
            jnp.clip(0.58 * angle, -0.23, 0.23),
        ),
        axis=-1,
    )


def _options(base):
    sign = jnp.repeat(jnp.array([-1.0, 1.0]), 5)
    speed = jnp.clip(jnp.linalg.norm(base[:, :2], axis=-1, keepdims=True), 0.04, 0.14)
    f = speed * jnp.tile(jnp.array([0.95, 0.81, 0.49, 0.11, -0.34]), 2)
    right = sign * jnp.tile(jnp.array([0.036, 0.064, 0.064, 0.064, 0.053]), 2)
    offset = sign * jnp.tile(jnp.array([0.09, 0.15, 0.21, 0.23, 0.23]), 2)
    turn = jnp.clip(base[:, 2:] * 0.5 + offset, -0.23, 0.23)
    sides = jnp.stack((f, jnp.broadcast_to(right, f.shape), turn), -1)
    return jnp.concatenate((base[:, None], sides), axis=1)


def _norm(x):
    delta = x - x.mean(-1, keepdims=True)
    return delta * jax.lax.rsqrt((delta**2).mean(-1, keepdims=True) + 1e-5)


def _linear(p, name, x):
    return x @ p[name + ".weight"].T + p[name + ".bias"]


def _mlp(p, name, x):
    h = _norm(_linear(p, name + ".0", x))
    h = h * p[name + ".1.weight"] + p[name + ".1.bias"]
    return _linear(p, name + ".3", jax.nn.silu(h))


def _context(p, point, base, prev):
    length = jnp.linalg.norm(point, axis=-1, keepdims=True)
    return jnp.concatenate(
        (
            point / jnp.maximum(length, 0.1),
            jnp.minimum(length / 4, 1),
            base / p["limits"],
            prev / p["limits"],
        ),
        -1,
    )


def _scores(p, ranges, point, base, prev):
    close = jax.nn.relu(1 - ranges / 1.6)
    pooled = [
        close.reshape(len(close), 4, 64),
        close.max(2),
        close.mean(2),
        close[:, :, 2:6].max(2),
        close[:, :, 5:].mean(2),
    ]
    views = _mlp(p, "view", jnp.concatenate(pooled, -1)).reshape(len(close), -1)
    z = _norm(_mlp(p, "project", views))
    context = _context(p, point, base, prev)
    h = jnp.concatenate((z, context), -1)
    intent = _mlp(p, "intent", h)
    actor = jnp.concatenate((z, intent, z * intent, context), -1)
    for layer in ("actor.0", "actor.2"):
        actor = jax.nn.silu(_linear(p, layer, actor))
    return z, _linear(p, "actor.4", actor), _mlp(p, "danger", h)


def _undo_turn(xy, yaw):
    c, s = jnp.cos(yaw), jnp.sin(yaw)
    x, y = xy[..., 0], xy[..., 1]
    return jnp.stack((c * x + s * y, c * y - s * x), axis=-1)


def _forecast(p, latent, point, prev, options):
    # GuardNet forecasts each candidate once, then scores the next tracking action.
    n = options.shape[1]
    z = jnp.repeat(latent[:, None], n, axis=1)
    before = jnp.repeat(prev[:, None], n, axis=1)
    h = jnp.concatenate((z, options / p["limits"], before / p["limits"]), -1)
    pred = _norm(z + _mlp(p, "forward_head", h))
    delta = 0.29 * options[..., :2] + 0.74 * _undo_turn(before[..., :2], before[..., 2])
    future = _undo_turn(point[:, None] - delta, options[..., 2])
    context = _context(p, future, track(future), options)
    hazard = jax.nn.sigmoid(_mlp(p, "danger", jnp.concatenate((pred, context), -1)))
    low, straight = p["horizon"]
    return low * hazard.min(-1) + straight * hazard[..., 0]


def command(p, ranges, point, previous):
    """Apply the frozen guard to observable inputs only. No map or scoring information."""
    base = track(point)
    mirror, risk, continuity, back, _, commit, _ = p["settings"]
    side = previous[:, 1:2]
    moving = (jnp.abs(side) > 0.051) & (previous[:, :1] < 0.13)
    latent, score, danger = _scores(p, ranges, point, base, previous)
    if "bypass" in p:
        # Both paired checkpoints use the zero-angle bypass and a mirrored ensemble.
        along = _undo_turn(previous[:, :2], previous[:, 2])
        gain = (along * point).sum(-1) / jnp.maximum(jnp.linalg.norm(point, axis=-1), 1e-12)
        gate = jnp.clip((0.075 - gain) / 0.075, 0, 1)[:, None] * moving
        risk = risk * (1 + (p["bypass"][1] - 1) * gate)
        signs = jnp.array([1.0, -1.0, -1.0])
        _, flipped, alt = _scores(
            p, ranges[:, (0, 3, 2, 1), :, ::-1], point * signs[:2], base * signs, previous * signs
        )
        undo = jnp.array([0, 6, 7, 8, 9, 10, 1, 2, 3, 4, 5])
        score = score + mirror * (flipped[:, undo] - score)
        danger = danger + mirror * (alt[:, undo] - danger)
    danger = jax.nn.sigmoid(danger)
    options = _options(base)
    switch = ((options[:, :, 1] * side < 0) & moving).at[:, 0].set(False)
    score = score - risk * danger - continuity * switch - back * (options[:, :, 0] < 0)
    score = score.at[:, 0].add(-commit * moving[:, 0] * jnp.minimum(5 * danger[:, 0], 1))
    if "horizon" in p:
        score = score - _forecast(p, latent, point, previous, options)
    decision = options[jnp.arange(len(base)), score.argmax(-1)]
    enabled = (jnp.linalg.norm(base[:, :2], axis=1) > 0.02) & (ranges.min((1, 2, 3)) < 1.6)
    return jnp.where(enabled[:, None], decision, base)


def _heading(delta, yaw):
    """Involutory transform between horizontal XY and forward/right."""
    c, s = jnp.cos(yaw), jnp.sin(yaw)
    x, y = delta[:, 0], delta[:, 1]
    return jnp.stack((x * c + y * s, x * s - y * c), axis=-1)


@partial(jax.jit, static_argnames=("blocks",))
def _run(params, start, goal, boxes, blocks):
    domain = jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0, 0.0]), (len(start), 4))
    initial = goal - start
    x = pilot.initialize(start, jnp.arctan2(initial[:, 1], initial[:, 0]))

    def plan(x, previous):
        rotation = ph.rotation(x)
        yaw = jnp.arctan2(rotation[:, 1, 0], rotation[:, 0, 0])
        ranges = jax.vmap(sense)(boxes, x[:, :3], yaw)
        point = _heading(goal - x[:, :3], yaw)
        action = command(params, ranges, point, previous)
        velocity = jnp.pad(_heading(action[:, :2], yaw) * 4, ((0, 0), (0, 1)))
        position = x[:, :3].at[:, 2].set(start[:, 2])
        delta = velocity - x[:, 7:10].at[:, 2].set(0.0)
        return action, (position, velocity, delta, yaw, -4 * action[:, 2])

    def ctbr(x, ref, t):
        pos, vel, delta, yaw, rate = ref
        # Match the guard's 0.29 current-motion coefficient at 250 ms.
        # A first-order velocity response avoids a step in velocity reference.
        dt = (t + 1.5) * ph.H
        decay = jnp.exp(-2.92 * dt)
        p = pos + dt * vel - (1 - decay) * delta / 2.92
        target = jnp.stack((p, vel - decay * delta, 2.92 * decay * delta), axis=1)
        u = pilot.command(x, target, yaw + dt * rate)
        return jnp.clip(u.at[:, 3].add(rate), ph.LOW, ph.HIGH)

    def advance(x, ref, offset):
        def step(x, t):
            return ph.step(x, ctbr(x, ref, t), domain)

        return jax.lax.scan(step, x, offset + jnp.arange(12) * 3)

    def block(carry, _):
        # Two 4 Hz observations occupy 75 ticks. The second comes at tick 37,
        # during a held CTBR command (ticks 36..38). Never reset actuator state.
        x, previous = carry
        action, ref = plan(x, previous)
        x, a = advance(x, ref, 0)
        u = ctbr(x, ref, 36)
        x = ph.tick(x, u, domain)
        previous, ref = plan(x, action)
        mid = x
        x = ph.tick(x, u, domain)
        late = x
        x = ph.tick(x, u, domain)
        middle = jnp.stack((mid, late, x))
        x, b = advance(x, ref, 2)
        ticks = jnp.concatenate((a.reshape(-1, *x.shape), middle, b.reshape(-1, *x.shape)))
        return (x, previous), ticks

    _, ticks = jax.lax.scan(block, (x, jnp.zeros_like(start)), None, length=blocks)
    return ticks.reshape(-1, *x.shape).swapaxes(0, 1)


def make(path=WEIGHT):
    """Return a batched rollout. The common scorer truncates at the first terminal tick."""
    params = load(path)

    def run(start, goal, boxes, seconds):
        ticks = round(seconds / ph.H)
        return _run(params, start, goal, boxes, (ticks + 74) // 75)[:, :ticks]

    return run
