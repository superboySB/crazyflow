"""NeuralIMC-style tracking, using an imperfect one-step CTBR predictor."""

import jax
import jax.numpy as j

from . import paths, plant

TITLE = "NeuralIMC"
TICKS = 10
DT = TICKS / 500
LENGTH = 500
STRIDE = 3
NAMES = ("poly", "zigzag", "star", "circle")
LEVELS = ("nominal", "mixed", "stress")
TRAIN = "mixed"
ERROR = 5.0
METHODS = ("ppo", "plain", "bptt", "ablate", "instant", "imcgrad", "imc")
GRAD = ("bptt", "ablate", "instant", "imcgrad")
SCALE = 1.0
CENTER = 1.4


def sample(key, n, t, name):
    k1, k2 = jax.random.split(key)
    if name in ("train", "poly", "zigzag"):
        poly, z = paths.pieces(k1, n, t, 1.5, 1.0, 2.0)
        zig = tuple(2 * a for a in z)
        if name == "train":
            pick = jax.random.bernoulli(k2, 0.5, (n, 1, 1))
            return tuple(j.where(pick, x, y) for x, y in zip(poly, zig, strict=True))
        return poly if name == "poly" else zig
    if name == "star":
        speed = jax.random.uniform(k1, (n, 1), minval=0.5, maxval=3.0)
        return paths.star(t, j.full((n, 1, 1), 2.0), speed)
    if name != "circle":
        raise KeyError(name)
    return paths.circle(j.broadcast_to(t, (n, len(t))))


def uncertainty(level, train):
    if level == "nominal":
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0
    if level == "mixed":
        return 0.08, 0.2, 0.15, 2.5, 0.8, 1
    if level == "stress":
        return 0.14, 0.4, 0.25, 3.3, 1.4, 2
    raise KeyError(level)


def attitude(level, train):
    if level == "nominal":
        return j.zeros(3)
    return j.array([0.16, 0.16, 0.4])


def norm(x):
    return j.sqrt(1e-12 + (x * x).sum(-1))


def score(x, ref, action, before, error, index, rot):
    yaw = j.arctan2(rot[:, 1, 0], rot[:, 0, 0])
    scale = j.array([8.0, 8.0, 2.0, 7.0])
    return (
        j.exp(-error)
        + 0.2 * j.exp(-j.abs(yaw))
        + 0.1 * j.exp(-norm(x.vel - ref[:, 3:]))
        + 0.5 * j.exp(-norm((action - before) * scale))
        + 0.5 * j.exp(-norm(action * scale))
    )


def features(window, x, rot, previous, feedback, method):
    if method in ("plain", "ablate"):
        feedback = j.zeros_like(feedback)
    if method == "instant":
        feedback = feedback.at[:, 9:].set(0.0)
    return j.concatenate([previous.reshape((len(window), -1)), feedback], -1)


def offset(x, rot):
    return -1.4 * j.arctan2(rot[:, 1:2, 0], rot[:, 0:1, 0])


def feedback(x, y, action, rot, prev, method):
    # Zero drag, immediate action, nominal thrust. Only measured past transitions.
    u = action * j.array([8.0, 8.0, 2.0, 7.0])
    R = plant.matrix(x)
    accel = R[:, :, 2] * (9.81 + u[:, 3:4]) - j.array([0.0, 0.0, 9.81])
    pos = x.pos + DT * x.vel + 0.5 * DT**2 * accel
    vel = x.vel + DT * accel
    if method in ("imc", "imcgrad"):
        a = DT * u[:, None, :3]
        angle = j.sqrt(j.sum(a * a, axis=-1, keepdims=True) + 1e-12)
        K = j.cross(R, a)
        predicted = (
            R + (j.sin(angle) / angle) * K + (0.5 * j.sinc(angle / (2 * j.pi)) ** 2) * j.cross(K, a)
        )

        def euler(M):
            return j.stack(
                (
                    j.arctan2(M[:, 2, 1], M[:, 2, 2]),
                    j.arcsin(j.clip(-M[:, 2, 0], -0.999999, 0.999999)),
                    j.arctan2(M[:, 1, 0], M[:, 0, 0]),
                ),
                1,
            )

        cos_dist = 1.0 - j.cos(euler(rot) - euler(predicted))
        return j.concatenate([y.pos - pos, y.vel - vel, cos_dist, j.zeros_like(prev[:, 9:])], 1)
    # Apply the first-order change in the body frame to each row of R.
    prediction = R + j.cross(R, DT * u[:, None, :3])
    E = j.swapaxes(prediction, 1, 2) @ rot
    skew = (E - j.swapaxes(E, 1, 2)) * 0.5
    orientation = skew[:, j.array([2, 0, 1]), j.array([1, 2, 0])]
    instant = j.concatenate(
        [(y.pos - pos) / (DT**2 * 2), (y.vel - vel) / (DT * 4), orientation / (DT * 3)], 1
    )
    instant = j.clip(instant, -5.0, 5.0)
    return j.concatenate([instant, 0.85 * prev[:, 9:] + 0.15 * instant], 1)


def failure(y, dist):
    return (
        (dist >= ERROR)
        | (j.max(j.abs(y.pos - j.array([0.0, 0.0, 1.0])), 1) > 5)
        | (y.pos[:, 2] < 0.1)
    )


DETERMINISTIC = ("circle",)
VIDEOS = ("star-stress", "circle-mixed", "zigzag-stress", "poly-nominal")
DIAGRAM = (
    "residual + CTBR prior",
    "Prediction error",
    "one-step rigid model\nvs. measured next state",
)
PLOT = (
    "plain-8192",
    "imc-2048",
    "imc-8192",
    "imc-32768",
    "ppo-8192",
    "imcgrad-8192",
    "ablate-8192",
    "bptt-8192",
)
PAIRS = (
    ("imc-8192", "plain-8192"),
    ("ppo-8192", "plain-8192"),
    ("imcgrad-8192", "ablate-8192"),
    ("bptt-8192", "ablate-8192"),
    ("imc-2048", "imc-8192"),
    ("imc-32768", "imc-8192"),
    ("bptt-8192", "ppo-8192"),
)
LAG = ("plain-8192", "imc-8192", "ppo-8192", "bptt-8192", "ablate-8192", "imcgrad-8192")
LAG += ("bptt-8192-lag",)
PAIRS += (("bptt-8192-lag", "bptt-8192"),)
PAIRS += (("imc-8192-aim", "plain-8192-aim"), ("imc-8192-aim", "imc-8192"))
