import hashlib

import jax
import jax.numpy as j
import numpy as np
import pytest

from lift import policy, source
from lift.evaluate import scene, statistics
from lift.learner import gae
from lift.tune import BASE
from lift.world import figure, training


def test_manifest():
    source.prepare()
    entries = (source.ROOT / "lock/official.sha256").read_text().splitlines()
    assert len(entries) == 42
    for entry in entries:
        digest, name = entry.split()
        assert hashlib.sha256((source.SRC / name).read_bytes()).hexdigest() == digest
    assert (source.SRC / "LICENSE").read_bytes() == (
        source.ROOT / "docs/CRAZYMARL-LICENSE"
    ).read_bytes()


def test_official_configs():
    cfg = training(2)
    assert cfg["trajectory"] == "random" and cfg["episode_length"] == 3072
    assert cfg["policy_freq"] == 250 and cfg["sim_steps_per_action"] == 1
    assert cfg["cable_length"] == 0.35 and cfg["payload_mass"] == 0.01
    assert cfg["obs_noise"] == 1
    assert cfg["reward_coeffs"]["collision_penalty_coef"] == -20.0
    assert scene("recovery", 2)["cable_length"] == 0.45
    assert scene("recovery-heavy", 2)["payload_mass"] == 0.02
    assert scene("recovery-noisy", 2)["obs_noise"] == 1
    assert scene("figure_eight", 2)["episode_length"] == 5000
    points = np.asarray(figure(5000))
    np.testing.assert_allclose(points[0], points[-1], atol=1.0e-12)
    np.testing.assert_allclose(points.max(0), [1, 1, 1.5], atol=1.0e-5)


def test_terminal_stops_gae():
    v = j.array([[1.0, 2.0], [4.0, 5.0]])
    r = j.array([[2.0, 3.0], [8.0, 7.0]])
    d = j.array([[True, False], [False, True]])
    boot = j.array([6.0, 20.0])
    adv = gae(v, r, d, boot, 0.9, 0.8)
    np.testing.assert_allclose(
        adv, [[1.0, 3 + 0.9 * 5 - 2 + 0.9 * 0.8 * 2], [8 + 0.9 * 6 - 4, 2]], rtol=2.0e-6
    )


def test_first_failure_and_conditioning():
    n = 6
    f = np.zeros((1000, n), np.int8)
    f[220, 1] = 1
    f[540, 1] = 3
    f[999, 2] = 5
    e = np.zeros_like(f, float) + np.array([0.07, 0.02, 0.18, 0.25, 0.5, 0.1])
    e[:500] = 1.0
    e[999, 2] = np.inf
    reports = dict(error=e, separation=np.full_like(e, 0.2), failure=f)
    a = statistics(reports, False)
    b = statistics(reports, True)
    assert a["code"].tolist() == [0, 1, 5, 0, 0, 0]
    assert a["first_failure"].tolist() == [1000, 220, 999, 1000, 1000, 1000]
    assert np.isnan(a["final"]).tolist() == [False, True, True, False, False, False]
    assert a["success"].tolist() == [True, False, False, False, False, True]
    assert b["success"].tolist() == [True, False, False, True, False, True]
    assert a["penalized"][1] == pytest.approx((220 + 780 * 3) / 1000)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_same_decentralized_inputs_and_tuning_anchor(n):
    actor = policy.init(jax.random.PRNGKey(92), (32, 64, 64, 64, 4), 0.01)
    x = jax.random.normal(jax.random.PRNGKey(33), (12, n, 28 + 3 * (n - 1)))
    assert policy.features(x).shape == (12, n, 32)
    a = policy.act(actor, x)
    b = policy.act((actor, j.asarray(BASE)), x, "tuned")
    c = policy.corrected(actor, x, j.tile(BASE, (12, 1)))
    np.testing.assert_allclose(a, b, atol=3.0e-7)
    np.testing.assert_allclose(a, c, atol=3.0e-7)
    assert a.shape == (12, n, 4) and np.all(np.abs(a) <= 1.0)
    if n == 3:
        y = x.at[..., 28:31].set(x[..., 31:34]).at[..., 31:34].set(x[..., 28:31])
        np.testing.assert_allclose(policy.act(actor, y), a, atol=3.0e-7)


def test_free_and_transfer_configs():
    assert training(1, free=True)["payload"] is False
    assert scene("recovery-no-payload", 1)["payload"] is False
    assert scene("recovery-no-payload", 1)["payload_mass"] == 0.0
    assert scene("recovery", 1)["payload_mass"] == 0.0065
    assert scene("recovery", 3)["cable_length"] == 0.30
    with pytest.raises(ValueError):
        training(2, free=True)
    raw = jax.random.normal(jax.random.PRNGKey(7), (6, 1, 28))
    mapped = policy.aligned(raw, "free")
    np.testing.assert_array_equal(mapped[..., 18:21], raw[..., 3:6])
    np.testing.assert_array_equal(policy.aligned(raw, "residual"), raw)


def test_paired_differences():
    from lift.plots import pair

    a = np.array([True, True, True, False, False])
    b = np.array([True, False, False, True, False])
    assert pair(a, b, np.random.default_rng(7)).startswith("1|2|1|1|+20.0|")


def test_official_array_conversion():
    from lift.original import compatible

    def identity(**kwargs):
        return kwargs["trajectory"]

    points = np.array(figure(5000))
    as_list = compatible(identity)(trajectory=points)
    assert isinstance(as_list, list)
    np.testing.assert_array_equal(points, np.asarray(as_list))
    assert compatible(identity)(trajectory="random") == "random"
    assert compatible(identity)(trajectory=None) is None
