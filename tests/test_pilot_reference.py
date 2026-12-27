"""Fixtures produced by scripts/reference.py from hash-verified PyTorch source."""

from pathlib import Path
from types import SimpleNamespace

import jax.numpy as j
import numpy as np

from pilot import paths, task


def test_reward_and_termination():
    with np.load(Path(__file__).with_name("reference.npz")) as data:
        a = {k: j.asarray(t) for k, t in data.items()}
    x = SimpleNamespace(pos=a["pos"], vel=a["vel"], omega=a["rate"])
    rot = j.zeros((len(x.pos), 3, 3)).at[:, 2, 2].set(a["tilt"])
    rot = rot.at[:, 1, 0].set(j.sin(a["angle"])).at[:, 0, 0].set(j.cos(a["angle"]))
    dist = j.linalg.norm(x.pos - a["ref"][:, :3], axis=1)
    r = task.score(x, a["ref"], a["action"], a["before"], dist, a["index"], rot)
    print("max reward difference", float(abs(r - a["reward"]).max()))
    np.testing.assert_allclose(r, a["reward"], atol=3e-6, rtol=0)
    expected = (
        a["done"] | (x.pos[:, 2] < 0.1) | (j.max(j.abs(x.pos - j.array([0.0, 0.0, 1.0])), 1) > 5.0)
    )
    np.testing.assert_array_equal(task.failure(x, dist), expected)


def test_upstream_curves():
    with np.load(Path(__file__).with_name("reference.npz")) as a:
        t, h, b = map(j.asarray, (a["t"], a["h"], a["knots"]))
        p, _ = paths.hermite(t, h, b[:, 1], b[:, 2], b[:, 4], b[:, 5])
        star = paths.star(j.asarray(a["u"]), j.full((1, 1, 1), 2.0), j.full((1, 1), 1.4))[0][0].T
        for key, result in (("poly", p), ("star", star)):
            print(key, "max position difference", float(abs(result - a[key]).max()))
            np.testing.assert_allclose(result, a[key], atol=6e-5, rtol=0)


def test_distance_threshold_is_strict():
    x = SimpleNamespace(pos=j.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]))
    np.testing.assert_array_equal(task.failure(x, j.array([4.999, 5.0])), [False, True])
