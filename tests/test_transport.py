"""Upstream task, released checkpoint and supplemental geometry checks."""

import jax
import numpy as np
import pytest

from transport import runtime as rt
from transport.diagnose import clearances
from transport.learn import restore, snapshot


def test_sources():
    rt.verify()


def test_unchanged_task_and_actual_horizon():
    task = rt.environment()
    assert task.max_episode_steps == 256 and task.max_step == 128
    assert task.params["n_obs"] == 5 and task.n_rays == 32 and task.top_k_rays == 8
    assert task.agent_radius == 0.09 and task.polygon_length == 0.2
    assert (
        task.agent_vertex_constraint == 0.2
        and rt.environment("demo").agent_vertex_constraint == 0.3
    )
    assert task.max_stiffness == 0.30 and rt.environment("demo").max_stiffness == 0.15
    assert task.min_num_agents == 3 and task.max_num_agents == 5
    assert task.n_cost == 4 and task.action_dim == 2


def test_independent_circle_clearance():
    # A square inscribed in the unit circle. Pad one inactive drone and one
    # zero-radius circle in contact, neither must change the true clearance.
    objects = np.zeros((1, 6))
    agents = np.array([[[4.0, 0.0], [5.0, 0.0], [6.0, 0.0], [7.0, 0.0], [1.2, 0.0]]])

    def both(center):
        return clearances(
            agents,
            np.array([center, [4.0, 0.0]]),
            np.array([0.1, 0.0]),
            objects,
            4,
            0.2,
            np.sqrt(2.0),
        )

    disc, poly = both([1.2, 0.0])
    assert float(disc) == pytest.approx(2.5)
    assert float(poly) == pytest.approx(0.1, abs=1e-6)
    _, poly = both([0.0, 0.0])
    assert float(poly) == pytest.approx(-np.sqrt(0.5) - 0.1)
    _, poly = both([0.5, 0.5])
    assert float(poly) == pytest.approx(-0.1, abs=1e-6)


def test_original_five_episode_installation_check_and_snapshot(tmp_path):
    env = rt.environment("demo")
    algo = rt.controller(env)
    fixture = np.loadtxt("release/reference/official.csv", delimiter=",")
    actor = algo.params["policy"]
    values = jax.device_get(rt.eval_fn(env, algo)(actor, rt.keys(1234, 5)))
    for k, i in (
        ("agents", 0),
        ("success", 8),
        ("reach20", 9),
        ("reach30", 10),
        ("reach50", 11),
    ):
        np.testing.assert_array_equal(values[k], fixture[:, i])
    np.testing.assert_allclose(values["safe_rate"] * 100, fixture[:, 7], atol=1e-4)
    for k, i in (("reward", 5), ("cost", 6), ("minimum", 12)):
        np.testing.assert_allclose(values[k], fixture[:, i], atol=0.002)
    saved = tmp_path / "policy.npz"
    snapshot(saved, algo, 0, 1.2)
    algo.policy_train_state = algo.policy_train_state.replace(
        params=jax.tree.map(lambda x: x * 0, actor)
    )
    assert restore(saved, algo) == (0, 1.2)
    for a, b in zip(
        jax.tree.leaves(actor), jax.tree.leaves(algo.params["policy"]), strict=True
    ):
        np.testing.assert_array_equal(a, b)


def test_guard_uses_only_visible_edges_and_preserves_pair_symmetry():
    from transport.guard import corrected

    # Two agents, a pair of directed links, one return per drone; 4 is padding.
    nodes = np.zeros((2, 17), np.float32)
    feat = np.zeros((6, 6), np.float32)
    feat[1, :4] = [0.19, 0.0, -0.08, 0.0]
    feat[2, :4] = -feat[1, :4]
    feat[4:, :2] = [0.0, 0.09]
    gains = (0.2, 76.0, 22.0)
    pad = np.full(6, 4)
    sent = np.array([4, 1, 0, 4, 4, 4])
    recv = np.array([4, 0, 1, 4, 4, 4])
    zero = np.zeros((2, 2))
    assert np.array_equal(corrected(zero, nodes, feat, pad, pad, gains), zero)
    out = np.array(corrected(zero, nodes, feat, recv, sent, gains))
    np.testing.assert_allclose(out.sum(0), 0.0, atol=1e-7)
    assert 0 < out[0, 0] <= 0.25 and out[0, 1] == 0.0
    recv[4] = 0
    sent[4] = 2
    out = np.array(corrected(zero, nodes, feat, recv, sent, gains))
    assert out[0, 1] > 0.0 and out[1, 1] == 0.0
    assert np.all(np.linalg.norm(out, axis=1) <= 0.250001)


def test_configured_reward_does_not_affect_held_out_task():
    from pathlib import Path

    import yaml

    reward = yaml.safe_load(Path("config/focus.yaml").read_text())["reward"]
    assert rt.environment(reward=reward).reward_dist2goal == 0.09
    assert rt.environment().reward_dist2goal == 0.06
    with pytest.raises(ValueError):
        rt.environment(reward={"agent_vertex_constraint": 1.0})


def test_primary_seeds_start_with_identical_networks_and_gru():
    env = rt.environment()
    networks = {}
    for seed in (31, 73, 211):
        algo = rt.controller(env, seed=seed)
        networks[seed] = jax.tree.leaves(
            (
                algo.init_rnn_state,
                algo.policy_train_state.params,
                algo.Vl_train_state.params,
                algo.Vh_train_state.params,
            )
        )
    for values in zip(*networks.values(), strict=True):
        for array in values[1:]:
            np.testing.assert_array_equal(values[0], array)
