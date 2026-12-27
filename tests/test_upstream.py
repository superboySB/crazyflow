"""Actual upstream rule outputs from an isolated pinned PyTorch fixture."""

import os

import jax.numpy as j
import numpy as np
import pytest

from volley import rules


def fixture(task):
    with np.load(os.getenv("CF_REFERENCE", "tests/reference.npz")) as row:
        return {
            k.removeprefix(task + "_"): j.asarray(v)
            for k, v in row.items()
            if k.startswith(task + "_")
        }


def test_upstream_duel():
    data = fixture("duel")
    outcome, draw = rules.duel_result(*(data[k] for k in ("pos", "body", "wrong", "ball", "turn")))
    np.testing.assert_array_equal(outcome, data["result"])
    np.testing.assert_array_equal(draw, data["draw"])


@pytest.mark.parametrize("task", ["juggle", "attack"])
def test_upstream_coop(task):
    dataset = fixture(task)
    inputs = [dataset[k] for k in ("pos", "ball", "vel", "before", "hit", "body", "turn")]
    score = rules.score(task, *inputs, 100, dense_weight=1.0)
    np.testing.assert_array_equal(score.done, dataset["done"])
    np.testing.assert_allclose(score.reward[:, 0], dataset["reward"], atol=5e-6)
    print(task, "max error", float(j.abs(score.reward[:, 0] - dataset["reward"]).max()))
