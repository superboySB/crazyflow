"""Invariants for turn boundaries, interactions, validation and published policy selection."""

from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from hcsp import league, plant, policy, train
from hcsp.compare import agents, arena, results, runner, world

RELEASE = Path("release/compare")
SEEDS = (11, 22, 33, 44, 55)


def test_team_gae_terminal_award_and_mask():
    valid = j.array([[True, True], [True, True], [True, False]])
    values = j.array([[0.3, 0.5], [0.2, 0.6], [0.1, 77.0]])
    adv, target = agents.gae(j.array([1.0, 0.7]), valid, values)
    # The second team ends one step early. The padded value may not bootstrap it.
    np.testing.assert_allclose(adv[:, 1], [0.1 + 0.97 * 0.1, 0.1, 0.0], atol=1e-6)
    np.testing.assert_allclose(
        adv[:, 0], [-0.1 + 0.97 * (-0.1 + 0.97 * 0.9), -0.1 + 0.97 * 0.9, 0.9], atol=1e-6
    )
    np.testing.assert_allclose(target[-1, 0], 1.0)


def test_episode_summary_excludes_illegal_and_post_terminal_contacts():
    e = j.zeros((6, 2, 6), dtype=j.int32)
    e = e.at[:, :, 0].set(j.array([[3, 3], [0, 0], [1, 1], [2, 2], [0, 0], [1, 1]]))
    e = e.at[2, 1, 5].set(1)
    raw = j.arange(24).reshape((6, 2, 2))
    segment = arena.summarize((j.zeros((6, 2, 6, 6)), j.zeros((6, 2, 6)), e, raw))
    np.testing.assert_array_equal(segment.touched, [[1, 1], [1, 0], [1, 0]])
    np.testing.assert_array_equal(segment.valid, [[1, 1], [1, 1], [1, 0]])
    np.testing.assert_array_equal(segment.pre_tanh[:, 0], raw[:3, 0])
    np.testing.assert_array_equal(arena.score(segment)[1:, 1], 0.0)


def test_actor_is_local_and_uses_actual_successor_state():
    p = plant.load_vehicle("release/vehicle.toml", "release/controller.toml")
    low = train.load(runner.LOW)
    actor = runner.actor_for(11)
    eps = jax.random.normal(jax.random.key(49), (3, 6, 2)) * 0.1
    key = jax.random.key(52)
    seg, _ = jax.jit(lambda a: arena.simulate(p, low, a, key, eps))(actor)
    assert seg.touched.all()
    obs = jax.vmap(arena.observe)(seg.source, seg.stage)
    assert obs.shape == (3, 6, 18)
    np.testing.assert_allclose(policy.mlp(actor, obs) + eps, seg.pre_tanh, atol=1e-5)
    np.testing.assert_allclose(seg.next.ball[:-1], seg.source.ball[1:])
    # Orange agents 2 and 3 are outside all three local observations.
    other = seg.source._replace(drones=seg.source.drones.at[:, :, 4:].add(2.0))
    np.testing.assert_allclose(jax.vmap(arena.observe)(other, seg.stage), obs)
    assert not j.allclose(
        jax.vmap(arena.central)(other, seg.stage), jax.vmap(arena.central)(seg.source, seg.stage)
    )


def test_time_matched_chooses_only_completed_validations():
    history = [
        {"seconds": 2, "reward": 0.1},
        {"seconds": 4, "reward": 0.4},
        {"seconds": 5, "reward": 0.2},
        {"seconds": 6, "reward": 0.8},
    ]
    assert results.timed(history, 5) == history[1]


def test_learned_outcome_and_cross_player_gradient():
    p = plant.load_vehicle("release/vehicle.toml", "release/controller.toml")
    model = train.load(RELEASE / "ma/11/world.npz")
    actor = train.load(RELEASE / "ma/11/actor.npz")
    low = train.load(runner.LOW)
    data, ctx = jax.jit(
        lambda a: arena.simulate(p, low, a, jax.random.key(71), j.zeros((3, 12, 2)))
    )(actor)
    start = jax.tree.map(lambda x: x[0], data.source)
    eps = j.zeros((3, 12, 2))

    @jax.jit
    def check(model, actor):
        seg = world.rollout(p, model, actor, start, ctx, eps)
        # PPO-WM and MA use the same expected score on one stochastic rollout.
        simulated = world.imagine(p, model, actor, start, ctx, eps).sum(0) / 4.5
        cut = results.credit(p, model, actor, start, ctx)
        # Zeroing the learned part must remove all aim dependence of outgoing velocity.
        blank = jax.tree.map(j.zeros_like, model)
        zero, _ = world.forward(p, blank, start, seg.stage[0], eps[0], ctx)
        changed, _ = world.forward(p, blank, start, seg.stage[0], eps[0] + 0.5, ctx)
        return agents.team_return(seg), simulated, cut, zero.ball, changed.ball

    score, expected, grad, zero, changed = check(model, actor)
    np.testing.assert_allclose(score, expected, atol=1e-6)
    np.testing.assert_allclose(zero, changed)
    assert grad["linked"] > 1e-7 and grad["cut"] == 0


def test_compare_release_validation_budget_and_provenance():
    read = results.load
    report = read(RELEASE / "results.json")
    assert report["key"] == results.TEST_KEY != runner.VALID_KEY
    assert report["n"] == 512 and len(report["rows"]) == len(SEEDS) * 3 * 3 * 2
    for seed in SEEDS:
        chosen = results.freeze(RELEASE, seed)
        assert chosen == report["selections"][str(seed)]
        initial = []
        for method in results.METHODS:
            root = RELEASE / method / str(seed)
            cfg = read(root / "config.json")
            assert cfg["low_hash"] == league.fingerprint(runner.LOW)
            assert cfg["steps"] == 1024 and cfg["batch"] == 256 and cfg["validate"] == 256
            assert cfg["simulated"] == (262144 if method == "mappo" else 8192)
            assert cfg["updates"] == (1024 if method == "mappo" else 992)
            if method == "ma":
                details = read(root / "model.json")
                assert details["held_episodes"] == 1024
                assert details["train_episodes"] == 7168
            events = EventAccumulator(
                str(root / "tensorboard"), size_guidance={"scalars": 0}
            ).Reload()
            validation = events.Scalars("validation/reward")
            history = read(root / "history.json")
            initial.append(validation[0].value)
            assert len(validation) == len(history) == 17
            assert [v.step for v in validation] == list(range(0, 1025, 64))
            np.testing.assert_allclose(
                [v.value for v in validation], [v["reward"] for v in history]
            )
            assert max(validation, key=lambda x: x.value).step == chosen[method]["best"]
            assert events.Scalars("train/reward")[-1].step == 1024
            if method == "ma":
                assert events.Scalars("model/objective")[-1].step == 4096
            for file in ("actor.npz", "timed.npz"):
                with np.load(root / file) as params:
                    assert params["w0"].shape == (18, 64) and params["w2"].shape == (64, 2)
                    assert all(np.isfinite(x).all() for x in params.values())
        np.testing.assert_allclose(initial, initial[0], atol=2e-5)

    for row in report["rows"]:
        assert row["win_count"] + row["loss_count"] <= report["n"]
        assert 0 <= row["reward"] <= 1 and 0 <= row["seconds_played"] <= 15.0
        np.testing.assert_allclose(row["win"], row["win_count"] / report["n"])


def test_per_episode_audit_and_limited_run():
    for metrics, scores in (
        ("results.json", "scores.npz"),
        ("limited.json", "limited-scores.npz"),
        ("clock.json", "clock-scores.npz"),
    ):
        report = results.load(RELEASE / metrics)
        for row in report["rows"]:
            weighted = row["pass_quality"] + row["set_quality"] + 2.5 * row["attack_quality"]
            np.testing.assert_allclose(row["reward"], weighted / 4.5, atol=1e-6)
        with np.load(RELEASE / scores) as table:
            assert table["reward"].shape == (len(report["rows"]), 512)
            for key in table.files:
                np.testing.assert_allclose(
                    table[key].mean(-1), [row[key] for row in report["rows"]], atol=3e-6
                )
            np.testing.assert_allclose(
                (table["net"] == 1).mean(-1), [r["win"] for r in report["rows"]]
            )
            np.testing.assert_allclose(
                (table["net"] == -1).mean(-1), [r["loss"] for r in report["rows"]]
            )
    for seed in SEEDS:
        path = RELEASE / "limited" / str(seed)
        cfg = results.load(path / "config.json")
        assert cfg["simulated"] == 8192 and cfg["updates"] == 32 and cfg["imagined"] == 0
        assert cfg["actor_hash"] == league.fingerprint(path / "actor.npz")
        events = EventAccumulator(str(path / "tensorboard")).Reload()
        series = events.Scalars("validation/reward")
        best = max(series, key=lambda point: point.value)
        assert len(series) == 17 and series[-1].step == 32
        assert best.step == results.load(path / "selection.json")["step"]


def test_clock_sensitivity_uses_same_deadline_for_all_seeds():
    report = results.load(RELEASE / "clock.json")
    deadline = max(
        results.load(RELEASE / "ma" / str(seed) / "history.json")[-1]["seconds"] for seed in SEEDS
    )
    assert deadline == report["deadline"]
    for seed in SEEDS:
        root = RELEASE / "mappo" / str(seed)
        best = results.timed(results.load(root / "history.json"), deadline)
        record = results.load(root / "clock.json")
        assert record.pop("hash") == league.fingerprint(root / "clock.npz")
        assert record == best
        rows = [row for row in report["rows"] if row["seed"] == seed]
        assert len(rows) == 3 and all(row["step"] == best["step"] for row in rows)
