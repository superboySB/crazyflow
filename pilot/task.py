"""SimpleFlight Track port. Source mappings and deviations in docs/protocol.md."""

import jax
import jax.numpy as j

from . import paths

TITLE = "SimpleFlight"
TICKS = 5
DT = TICKS / 500
LENGTH = 1000
STRIDE = 5
NAMES = ("poly", "zigzag", "pentagram", "slow", "normal", "fast")
LEVELS = ("nominal", "mixed", "stress")
ERROR = 1.0
METHODS = ("direct", "ppo", "bptt", "blind", "freegrad")
TRAIN = "mixed"


def sample(key, n, t, name):
    k1, k2 = jax.random.split(key)
    if name in ("train", "poly", "zigzag"):
        poly, zig = paths.pieces(k1, n, t, 2.5, 1.0)
        if name == "train":
            pick = jax.random.bernoulli(k2, 0.5, (n, 1, 1))
            return tuple(j.where(pick, x, y) for x, y in zip(poly, zig, strict=True))
        return poly if name == "poly" else zig
    if name == "pentagram":
        return paths.star(t, j.full((n, 1, 1), 0.7), j.ones((n, 1)))
    return paths.eight(j.broadcast_to(t, (n, len(t))), dict(slow=15.0, normal=5.5, fast=3.5)[name])


def uncertainty(level, train):
    # half-ranges for mass, drag, motor response, horizontal and vertical wind, delay
    if level == "nominal":
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0
    if level == "mixed":
        return 0.055, 0.18, 0.10, 0.80, 0.22, 1
    if level == "stress":
        return 0.10, 0.32, 0.20, 1.6, 0.50, 2
    raise KeyError(level)


def attitude(level, train):
    if train:
        return j.array([0.2, 0.2, 1.0]) * j.pi
    if level == "nominal":
        return j.zeros(3)
    return j.array([0.16, 0.16, j.pi])


def score(x, ref, action, before, error, index, rot):
    pos = 5 * j.exp(-error)
    tilt = 0.5 / (1 + (1 - rot[:, 2, 2]) ** 2)
    spin = 0.5 / (1 + x.omega[:, 2] ** 4)
    diff = j.sqrt(1.0e-12 + j.sum((action - before) ** 2, 1))
    return pos * (1 + tilt + spin) + 2 * j.exp(-diff) * (index > 1)


def features(window, x, rot, previous, feedback, method):
    return previous.reshape((window.shape[0], -1))


def offset(x, rot):
    return j.zeros_like(x.vel[:, :1])


def feedback(x, y, action, rot, prev, method):
    return prev


def failure(y, dist):
    return (dist > ERROR) | (y.pos[:, 2] < 0.1)


GRAD = ("bptt", "freegrad")
SCALE = 10.0
CENTER = 11.0
DETERMINISTIC = ("pentagram", "slow", "normal", "fast")
VIDEOS = ("fast-stress", "zigzag-mixed", "poly-stress", "pentagram-nominal")
DIAGRAM = (
    "direct or residual",
    "Observation loop",
    "relative preview and\nprevious three commands",
)
PLOT = ("direct-8192", "ppo-2048", "ppo-8192", "ppo-32768", "bptt-8192", "bptt-32768")
PAIRS = (
    ("bptt-8192", "ppo-8192"),
    ("direct-8192", "ppo-8192"),
    ("blind-8192", "ppo-8192"),
    ("ppo-2048", "ppo-8192"),
    ("ppo-32768", "ppo-8192"),
    ("bptt-32768", "bptt-8192"),
)
PAIRS += (
    ("direct-8192-long", "direct-8192"),
    ("direct-8192-long", "direct-32768-long"),
    ("freegrad-8192-long", "direct-8192-long"),
    ("ppo-8192-long", "ppo-8192"),
)
LAG = ("ppo-8192", "bptt-8192", "direct-8192-long", "freegrad-8192-long", "ppo-8192-long")
LAG += ("bptt-8192-lag",)
PAIRS += (("bptt-8192-lag", "bptt-8192"),)
