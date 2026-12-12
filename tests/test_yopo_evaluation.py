"""Failure cases and paired-accounting invariants for the two simulators."""

import copy

import jax.numpy as jnp
import numpy as np
import pytest

from crazyflow.yopo import evaluate, report
from crazyflow.yopo.world import RADIUS


def test_columns_and_view():
    for seed in range(10):
        boxes = evaluate.columns(seed)
        np.testing.assert_array_equal(evaluate.columns(seed), boxes)
        assert boxes.shape == (100, 6)
        line = np.linspace(evaluate.START, evaluate.GOAL, 501)
        gap = np.abs(line[:, None] - boxes[:, :3]) - boxes[:, 3:]
        distance = np.linalg.norm(np.maximum(gap, 0), axis=-1)
        assert distance[[0, -1]].min() >= 1.5
        assert distance[:451].min() == 0
    np.testing.assert_allclose(evaluate.attitude(jnp.zeros(3), 0.0), np.eye(3))
    for yaw in (-2.0, 0.0, 1.2):
        rot = evaluate.attitude(jnp.array([1.0, 2.0, -1.0]), yaw)
        np.testing.assert_allclose(rot.T @ rot, np.eye(3), atol=1e-6)
        assert np.linalg.det(rot) == pytest.approx(1.0)


def example():
    def result(*, time=9.0, hit=None):
        arrived = time < 25
        return dict(
            seconds=time,
            initial_sha256="init",
            distance_to_goal_m=4.0 if arrived else 7.0,
            first_contact_s=dict(center=None, sphere=hit),
            center=evaluate.outcome(None, arrived),
            sphere=evaluate.outcome(hit, arrived),
        )

    rows = [
        dict(seed=10, map_sha256="X", policy=result(hit=0.0), original=result(hit=0.0)),
        dict(seed=11, map_sha256="Y", policy=result(), original=result(time=25.0)),
        dict(seed=12, map_sha256="Z", policy=result(hit=2.0), original=result()),
    ]
    counts = {
        k: {
            metric: {v: sum(row[k][metric] == v for row in rows) for v in report.OUTCOMES}
            for metric in report.METRICS
        }
        for k in report.POLICIES
    }
    return dict(
        rows=rows,
        episodes=3,
        completed=3,
        models=dict(original=report.BASELINE_SHA),
        summary=counts,
        envelope_radius_m=RADIUS,
        arrival_radius_m=5.0,
        timeout_s=25,
    )


def test_keep_timeouts_and_initial_hits():
    data = example()
    stats = report.paired(data)
    assert stats["center"]["only_policy"] == 1
    assert stats["sphere"]["initial_hits"] == 1
    assert stats["sphere"]["episodes"] == 3
    assert stats["sphere"]["delta_pp"] == 0.0
    assert stats["sphere"]["both_failed"] == 1
    assert stats["sphere"]["only_original"] == 1
    assert stats["sphere"]["only_policy"] == 1


def test_reject_incomplete_or_unpaired_data():
    valid = example()
    for key, bad in (("completed", 2), ("envelope_radius_m", 0.01), ("timeout_s", 24)):
        with pytest.raises(ValueError):
            report.paired({**valid, key: bad})
    for key, bad in (("initial_sha256", "different"), ("sphere", "success"), ("seconds", 26)):
        altered = copy.deepcopy(valid)
        altered["rows"][0]["policy"][key] = bad
        with pytest.raises(ValueError):
            report.paired(altered)
