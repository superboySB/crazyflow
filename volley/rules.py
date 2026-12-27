"""Court, contact and reward rules adapted from VolleyBots at 10e3701."""

from typing import NamedTuple

import jax
import jax.numpy as j

from . import policy as pi

ANCHORS = {
    "juggle": j.array([[4.5, -2.5, 2.0], [4.5, 2.5, 2.0]]),
    "attack": j.array([[2.0, -2.5, 2.5], [2.0, 2.5, 3.5]]),
    "duel": j.array([[1.5, 0.0, 2.0], [-1.5, 0.0, 2.0]]),
}
HORIZON = {"juggle": 1600, "attack": 1600, "duel": 2000}
TARGET = j.array([-4.5, 0.0])


def net(b, radius, width):
    return (j.abs(b[..., 0]) < radius) & (j.abs(b[..., 1]) < width / 2) & (b[..., 2] < 2.43)


def out(b, length, width):
    return (j.abs(b[..., 0]) > length / 2) | (j.abs(b[..., 1]) > width / 2)


def duel_result(pos, body, wrong, ball, turn):
    """Return +1 near wins, -1 far wins, 0 neither. Draw is both at fault."""
    previous = j.arange(2) != turn[:, None]
    error = wrong | body
    blame = j.where(error.any(-1, keepdims=True), error, previous)
    drone_net = (pos[..., 0] * ANCHORS["duel"][:, 0]) < 0.0
    outside = out(ball, 6, 3)
    ground = (ball[:, 2] < 0.2) & ~outside
    side = (ball[:, :1] * ANCHORS["duel"][:, 0]) > 0.0
    blocked = net(ball, 0.3, 3)
    fault = error | drone_net | (ground[:, None] & side) | ((blocked | outside)[:, None] & blame)
    result = fault[:, 1].astype(j.int32) - fault[:, 0].astype(j.int32)
    return result, fault.all(-1)


def length(v):
    return j.sqrt(j.maximum((v**2).sum(-1), 1e-12))


class Score(NamedTuple):
    done: jax.Array
    result: jax.Array
    code: jax.Array
    hit: jax.Array
    cross: jax.Array
    high: jax.Array
    in_target: jax.Array
    downward: jax.Array
    reward: jax.Array


def score(task, pos, b, v, before, hit, body, count, cross_gap, dense_weight=0.5):
    current = count % 2
    valid = j.arange(2) == current[:, None]
    if task == "attack":
        valid &= count[:, None] < 2
    wrong = hit & ~valid
    correct = hit & valid
    success = correct.any(-1)
    turn = count + success.astype(j.int32)
    fault = wrong | body
    ground = b[:, 2] < 0.2
    zeros = j.zeros_like(success)
    d = length(pos[..., :2] - b[:, None, :2])
    if task == "duel":
        result, draw = duel_result(pos, body, wrong, b, turn % 2)
        low = pos[..., 2] < 0.3
        drone = low | (pos[..., 0] * ANCHORS[task][:, 0] < 0)
        done = (result != 0) | draw | low.any(-1)
        crossing = (before[:, 0] * b[:, 0] <= 0) & (before[:, 0] != b[:, 0])
        outside = out(b, 6.0, 3.0)
        blocked = net(b, 0.3, 3.0)
        a = j.abs(pos[..., :2])
        penalty = (j.maximum(0.5 - a, 0.0) + j.maximum(a - j.array([2.5, 1.0]), 0.0)).sum(-1)
        penalty += j.maximum(j.abs(pos[..., 2] - 2) - 1, 0.0)
        reward = 100.0 * result[:, None] * j.array([1.0, -1.0]) + 5.0 * correct - 100.0 * low
        # One half weight on dense terms because the reference runs at 50 Hz.
        reward += dense_weight * (0.5 * valid / (1.0 + d) - 0.2 * penalty)
        downward = target = high = zeros
        large = zeros
    else:
        outside = out(b, 18.0, 9.0)
        blocked = net(b, 0.1, 9.0)
        large = b[:, 2] > 16.0
        ball = ground | large | blocked | outside
        distance = j.maximum(length(pos - ANCHORS[task]) - 0.5, 0.0).mean(-1)
        if task == "juggle":
            drone = (pos[..., 2] < 0.4) | net(pos, 0.2, 9.0)
            crossing = (j.abs(b[:, 1]) <= 0.1) & (cross_gap > 6)
            high = crossing & (b[:, 2] > 4.0)
            downward = target = zeros
            role = j.where(j.arange(2) == (turn % 2)[:, None], 1.0, -1.0)
            direction = (pos[:, 1, :2] - pos[:, 0, :2]) * j.where(turn % 2 == 1, 1.0, -1.0)[:, None]
            sparse = success.astype(j.float32) + high - 10.0 * (ball + 0.5 * drone.sum(1))
        else:
            drone = (pos[..., 2] < 0.2) | (pos[..., 0] < 0.0)
            crossing = (b[:, 0] <= -0.1) & (before[:, 0] > -0.1) & (turn == 2)
            downward = correct[:, 1] & (v[:, 2] < 0.0)
            radial = length(b[:, :2] - TARGET)
            landed = ground & (turn == 2)
            target = landed & (radial < 1.0)
            high = zeros
            role = j.array([[1.0, 0.0], [-1.0, 1.0], [0.0, -1.0]])[turn]
            direction = j.where(
                correct[:, 0:1], pos[:, 1, :2] - pos[:, 0, :2], TARGET - pos[:, 1, :2]
            )
            sparse = 5.0 * (success.astype(j.float32) + downward + crossing + target)
            sparse -= 10.0 * ball + 10.0 * drone.any(-1)
            sparse += 0.2 * correct[:, 1] * j.maximum(
                5.0 - v[:, 2], 0.0
            ) + 0.2 * landed * j.maximum(10.0 - radial, 0.0)
        done = ball | drone.any(-1) | fault.any(-1)
        result = j.zeros_like(turn)
        cosine = (pi.unit(direction) * pi.unit(v[:, :2])).sum(-1)
        dense = 0.05 * ((role / (1.0 + d)).mean(-1) - distance)
        # The cooperative critic optimizes the average reward of the two players.
        reward = sparse + dense_weight * dense + 0.5 * success * cosine - 5.0 * fault.sum(-1)
        reward = j.repeat(reward[:, None], 2, -1)
    code = j.select(
        [fault.any(-1), drone.any(-1), blocked, outside, ground, large],
        [1, 2, 3, 4, 5, 6],
        default=0,
    )
    return Score(done, result, code, success, crossing, high, target, downward, reward)
