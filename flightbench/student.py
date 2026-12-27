"""Map-free student controller. Inputs include onboard state and the next gate/goal."""

import jax
import jax.numpy as j
from jax.scipy.spatial.transform import Rotation

from . import env, net


def observe(bank, f, mode):
    b = f.body
    current = bank["gates"][f.scene, j.minimum(f.gate, 3)]
    goal = bank["goal"][f.scene]
    # No reference, scene ID, clearance, future path or teacher commands.
    features = [
        b.pos / 15.0,
        b.vel / 5.0,
        b.omega * 0.35,
        Rotation.from_quat(b.quat).as_matrix().reshape(-1, 9),
        current / 15.0,
        goal / 15.0,
        j.tanh((current - b.pos) * 0.25),
    ]
    freq = j.pi * j.array([0.125, 0.25, 0.5, 1.0])
    wave = (b.pos[..., None] * freq).reshape(len(f.scene), -1)
    features.extend((j.cos(wave), j.sin(wave)))
    if mode == "vision":
        features.append(env.rays(bank, f))
    return j.concatenate(features, axis=-1)


def init(key, inputs):
    sizes = [inputs, 192, 192, 192, 5]
    return tuple(
        (jax.random.normal(jax.random.fold_in(key, i), (m, n)) * (1.3 / j.sqrt(m)), j.zeros(n))
        for i, (m, n) in enumerate(zip(sizes[:-1], sizes[1:], strict=True))
    )


def predict(net, obs):
    for w, b in net[:-1]:
        obs = jax.nn.silu(obs @ w + b)
    return obs @ net[-1][0] + net[-1][1]


def label(model, b, cmd):
    # Regress the feed-forward term, keeping known velocity damping explicit.
    z = Rotation.from_euler("xyz", cmd[:, :3]).as_matrix()[..., 2]
    acc = cmd[:, 3:] * z / model[0]["mass"] - j.array([0.0, 0.0, 9.81])
    aim = (acc + b.vel * j.array([3.0, 3.0, 4.0])) / j.array([16.0, 16.0, 8.0])
    return j.column_stack((aim, j.cos(cmd[:, 2]), j.sin(cmd[:, 2])))


def decode(model, b, output):
    acc = output[:, :3] * j.array([16.0, 16.0, 8.0]) - b.vel * j.array([3.0, 3.0, 4.0])
    return env.acceleration_to_cmd(model, acc, j.arctan2(output[:, 4], output[:, 3]))


def augmented(bank, f, prior, mode):
    obs = observe(bank, f, mode.removesuffix("_rl"))
    return j.column_stack([obs, predict(prior, obs)])


def residual(model, b, obs, act):
    # Bounded correction to an immutable DAgger student. There is no reference
    # polyline or teacher command in these inputs.
    pred = obs[:, -5:]
    acc = pred[:, :3] * j.array([16.0, 16.0, 8.0]) - b.vel * j.array([3.0, 3.0, 4.0])
    acc += j.array([2.4, 2.4, 1.8]) * act[:, :3]
    yaw = j.arctan2(pred[:, 4], pred[:, 3]) + 0.22 * act[:, 3]
    return env.acceleration_to_cmd(model, acc, yaw)


def command(bank, model, f, weights, mode):
    if mode.endswith("_rl"):
        obs = augmented(bank, f, weights[:4], mode)
        return residual(model, f.body, obs, j.tanh(net.mean(weights[4:], obs)))
    return decode(model, f.body, predict(weights, observe(bank, f, mode)))
