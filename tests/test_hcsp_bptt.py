"""Operator, gradient and archive checks for the second HCSP experiment."""

import json
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from hcsp import league, plant, train
from hcsp.compare import agents, arena, gradcheck, mimic, overview, runner, study

ROOT = Path("release/bptt")
SEEDS = [11, 22, 33, 44, 55]


def read(path):
    return json.loads(path.read_text())


def test_real_lambda_return_is_detached_and_stops_at_the_first_fault():
    r = j.array([[0.1, 0.15], [0.2, 0.3], [0.4, 0.0]])
    valid = j.array([[True, True], [True, True], [True, False]])
    values = j.array([[0.0, 0.0], [0.5, 0.4], [0.6, 100.0]])
    target = mimic.lambda_returns(r, valid, values)
    middle = 0.2 + 0.05 * 0.6 + 0.95 * 0.4
    np.testing.assert_allclose(
        target[:, 0], [0.1 + 0.05 * 0.5 + 0.95 * middle, middle, 0.4], atol=1e-6
    )
    np.testing.assert_allclose(target[:, 1], [0.15 + 0.05 * 0.4 + 0.95 * 0.3, 0.3, 0.0], atol=1e-6)
    np.testing.assert_array_equal(
        jax.grad(lambda v: mimic.lambda_returns(r, valid, v).sum())(values), 0.0
    )


def test_window_restart_and_terminal_gradient_ablation():
    p = plant.load_vehicle("release/vehicle.toml", "release/controller.toml")
    low = train.load(runner.LOW)
    actor = train.load("release/compare/ma/11/actor.npz")
    model = train.load("release/compare/ma/11/world.npz")
    critic = agents.network(jax.random.key(99), (60, 96, 96, 1), gain=0.3)
    eps = j.zeros((3, 6, 2))
    seg, ctx = jax.jit(lambda w: arena.simulate(p, low, w, jax.random.key(29), eps))(actor)

    @jax.jit
    def check(e):
        def windows(a, off):
            return mimic.windows(p, model, critic, actor, seg, ctx, a, 1, detach_value=off)

        def objective(a, off):
            r, tail = windows(a, off)
            return (r + tail).sum()

        on, gradient = jax.value_and_grad(objective)(e, False)
        off, ablated = jax.value_and_grad(objective)(e, True)
        future = jax.grad(lambda a: windows(a, False)[0][1:].sum())(e)
        return on, off, gradient, ablated, future

    value, cut, g, h, remaining = check(eps)
    np.testing.assert_allclose(value, cut)
    assert np.linalg.norm(g[0] - h[0]) > 1e-6
    np.testing.assert_allclose(g[1:], h[1:], atol=1e-7)
    np.testing.assert_array_equal(remaining[0], 0.0)
    assert np.linalg.norm(remaining[1:]) > 1e-6


def test_piecewise_crazyflow_vjp_matches_a_two_sided_difference():
    sample = gradcheck.check(12)
    stable = sample["probes"][1]["stable"]
    assert sample["rms_reverse"] > 0.01
    assert stable["n"] >= 6 and stable["cosine"] > 0.995 and stable["median"] < 0.01


def test_study_checkpoints_and_training_cost():
    report = read(ROOT / "study/results.json")
    choices = study.manifest(ROOT, SEEDS)
    assert choices == report["selection"]
    assert choices["simulator_cap"] == 266240
    assert not list(ROOT.rglob("snapshots"))
    for s in SEEDS:
        initial = []
        for method in study.ALL:
            path = study.folder(ROOT, method, s)
            cfg = read(path / "config.json")
            entries = choices["seeds"][str(s)][method]["entries"]
            history = read(path / "history.json")
            assert len(history) == 17 and cfg["validate"] == 256
            assert cfg["steps"] * cfg["batch"] == 524288
            assert cfg["steps"] == (2048 if method in study.EXTENSIONS else 512)
            simulated = cfg["simulated"]
            if method in ("mappo", "physical"):
                assert simulated == 524288 and cfg["imagined"] == 0
                assert not (path / "world.npz").exists()
            elif method in ("ma", "long_ma"):
                assert simulated == 8192 and cfg["imagined"] == 516096
            else:
                assert simulated == 266240 and cfg["imagined"] == 258048
                assert cfg["model_steps"] == 8 * (cfg["steps"] + 3 * cfg["collect"])
                assert cfg["critic_steps"] == cfg["steps"]
                assert cfg["critic_hash"] == league.fingerprint(path / "critic.npz")
                assert cfg["world_hash"] == league.fingerprint(path / "world.npz")
            if method in study.MAIN:
                assert entries["clock"]["time"] <= choices["deadline"]
                if method in ("physical", "mappo"):
                    assert entries["real"]["step"] * cfg["batch"] <= 266240
            events = EventAccumulator(
                str(path / "tensorboard"), size_guidance={"scalars": 0}
            ).Reload()
            trace = events.Scalars("validation/reward")
            initial.append(trace[0].value)
            np.testing.assert_allclose([v.value for v in trace], [h["reward"] for h in history])
            assert entries["full"]["step"] == max(trace, key=lambda v: v.value).step
            assert trace[-1].step == cfg["steps"]
            for name in events.Tags()["scalars"]:
                assert all(np.isfinite(v.value) for v in events.Scalars(name))
        np.testing.assert_allclose(initial, initial[0], atol=2e-5)


def test_study_episode_metrics_and_aggregate():
    root = ROOT / "study"
    result = read(root / "results.json")
    assert len({runner.VALID_KEY, result["holdout"], result["previous"]}) == 3
    assert result["n"] == 512 and len(result["rows"]) == 330
    assert overview.summarize(result) == read(root / "summary.json")
    with np.load(root / "episodes.npz") as raw:
        scores, net = raw["reward"], raw["net"]
        assert scores.shape == net.shape == (330, 512)
        rows = result["rows"]
        np.testing.assert_allclose(scores.mean(-1), [row["reward"] for row in rows])
        np.testing.assert_allclose((net == 1).mean(-1), [row["win"] for row in rows])
        np.testing.assert_allclose((net == -1).mean(-1), [row["loss"] for row in rows])
        for row in rows:
            expected = (
                row["pass_quality"] + row["set_quality"] + 2.5 * row["attack_quality"]
            ) / 4.5
            np.testing.assert_allclose(expected, row["reward"], atol=1e-6)
    for probes in result["model"].values():
        assert probes["mimic"]["terminal_first_aim"] > 0.0
    assert read(root / "gradcheck.json")["probes"][1]["stable"]["cosine"] > 0.995


def test_frozen_model_control_has_same_forward_path_as_ma_and_a_different_reverse_path():
    from hcsp.compare import frozen, world

    p = plant.load_vehicle("release/vehicle.toml", "release/controller.toml")
    low = train.load(runner.LOW)
    actor = train.load("release/compare/ma/11/actor.npz")
    model = train.load("release/compare/ma/11/world.npz")
    critic = agents.network(jax.random.key(99), (60, 96, 96, 1), gain=0.3)
    eps = j.zeros((3, 6, 2))
    seg, ctx = jax.jit(lambda w: arena.simulate(p, low, w, jax.random.key(38), eps))(actor)
    start = jax.tree.map(lambda x: x[0], seg.source)

    @jax.jit
    def check(e):
        def scores(a):
            return frozen.dream(p, model, critic, actor, start, ctx, a)

        direct = world.imagine(p, model, actor, start, ctx, e) / 4.5
        forecast = scores(e)[5]
        credit = jax.grad(lambda a: scores(a)[6].sum())(e)
        residual = jax.grad(lambda a: scores(a)[5][2].sum())(e)
        return direct, forecast, credit, residual

    a, b, grad, late = check(eps)
    np.testing.assert_allclose(a, b, atol=1e-6)
    np.testing.assert_array_equal(grad[2], 0.0)
    assert np.linalg.norm(grad[:2]) > 0
    np.testing.assert_array_equal(late[:2], 0.0)
    assert np.linalg.norm(late[2]) > 0
    target = frozen.returns(j.ones((3, 1)), j.array([[1.0], [0.5], [0.25]]), j.zeros((3, 1)))
    middle = 0.5 * (1 + 0.95 * 0.25)
    np.testing.assert_allclose(target[:, 0], [1 + 0.95 * middle, middle, 0.25], atol=1e-6)


def test_study_frozen_model_critic_uses_the_same_transition_and_cost():
    report = read(ROOT / "study/frozen.json")
    assert report["holdout"] == study.STUDY_KEY and len(report["rows"]) == 15 and report["n"] == 512
    with np.load(ROOT / "study/frozen.npz") as data:
        np.testing.assert_allclose(
            data["reward"].mean(-1), [r["reward"] for r in report["rows"]], atol=2e-6
        )
    for seed in SEEDS:
        path = study.folder(ROOT, "frozen", seed)
        cfg = read(path / "config.json")
        ref = study.folder(ROOT, "ma", seed)
        cost = read(ref / "model.json")
        assert cfg["world_hash"] == league.fingerprint(ref / "world.npz")
        assert cfg["actor_hash"] == league.fingerprint(path / "actor.npz")
        assert cfg["critic_hash"] == league.fingerprint(path / "critic.npz")
        assert cfg["simulated"] == 8192 and cfg["imagined"] == 516096
        assert cfg["shared_charge_seconds"] == cost["collect_seconds"] + cost["fit_seconds"]
        events = EventAccumulator(str(path / "tensorboard")).Reload()
        val = events.Scalars("validation/reward")
        assert max(val, key=lambda x: x.value).step == read(path / "selection.json")["step"]
        assert len(val) == 17 and val[-1].step == 512


def test_study_cpu_reproduction_covers_all_primary_methods_and_cases():
    audit = read(ROOT / "study/audit.json")
    assert audit["device"] == "cpu" and audit["episodes"] == 512
    rows = audit["rows"]
    assert {(r["seed"], r["method"], r["case"]) for r in rows} == {
        (11, m, c) for m in study.MAIN for c in study.CASES
    }
    assert max(abs(r["score_delta"]) for r in rows) < 1e-4
    assert sum(r["complete_differences"] for r in rows) == 0
    assert sum(r["outcome_differences"] for r in rows) <= 3
