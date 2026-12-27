"""Guard the paired experiment, physical restarts and the two actor-gradient paths."""

import json
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from pursuit import learning, plant
from pursuit.marl import common as c
from pursuit.marl import extended, online, paired, ppo, real, sensitivity, world

ROOT = Path("release/extended")
FIXED = Path("release/marl/world")


def test_lambda_returns_equal_gae_targets_and_stop_at_terminal():
    r = jnp.array([[1.0, 2.0], [3.0, 2.0], [1.0, 0.0]])
    v = jnp.array([[1.0, 0.2], [2.0, 0.5], [3.0, 0.5]])
    np.testing.assert_allclose(
        online.lambda_returns(r, v, 0.95), v + ppo.advantages(r, v, 0.95), atol=1e-6
    )
    np.testing.assert_allclose(online.lambda_returns(r, v, 1.0)[0], [5.0, 4.0])
    grad = jax.grad(lambda values: online.lambda_returns(r, values, 0.95).sum())(v)
    np.testing.assert_array_equal(grad, 0.0)


def test_restarted_physics_matches_logged_window_and_terminal_value_has_gradient(monkeypatch):
    low, metadata = learning.read(world.LOW)
    tables = metadata["tables"]
    actor = c.actor_init(31)
    value = c.network(jax.random.key(33), [100, 128, 128, 1], 0.1)
    scene = c.train_scene(jax.random.key(12), 4)
    eps = c.STD * jax.random.normal(jax.random.key(53), (c.H, 4, 3, 3))
    path = jax.jit(lambda a: real.episode(low, tables, a, scene, eps, "online"))(actor)
    index = jnp.array([2, 13, 34, 77])
    initial, perturb, expected = online.select(path, index, eps, 3)
    assert np.any(initial.attitude.prev_ang_vel != 0)
    np.testing.assert_array_equal(initial.steps[:, 0], 50 * index)

    def disabled(*args, **kwargs):
        raise AssertionError("Direct BPTT may not call a learned transition")

    monkeypatch.setattr(world, "transition", disabled)

    def run(noise):
        reward, terminal = online.window(
            actor, value, None, low, tables, scene, initial, index, noise
        )
        return terminal.sum(), (reward, terminal)

    (_, (reward, terminal)), grad = jax.jit(jax.value_and_grad(run, has_aux=True))(perturb)
    np.testing.assert_allclose(reward, expected, atol=2e-3)
    assert terminal[-1] == 0 and np.all(grad[:, -1] == 0)
    assert np.linalg.norm(grad[0, 0]) > 1e-8 and np.isfinite(grad).all()


def test_online_imagination_never_steps_real_plant(monkeypatch):
    low, metadata = learning.read(world.LOW)
    tables = metadata["tables"]
    scene = c.train_scene(jax.random.key(17), 4)
    actor = c.actor_init(11)
    value = c.network(jax.random.key(33), [100, 128, 128, 1], 0.1)
    eps = jnp.zeros((2, 4, 3, 3))
    zeros = jnp.zeros_like(scene.agents)
    data = plant.initialize(tables, scene.agents, zeros, *scene[3:])
    initial = real.snapshot((data, zeros, c.reset(scene)))

    def disabled(*args, **kwargs):
        raise AssertionError("Online imagination may not call plant.advance")

    monkeypatch.setattr(plant, "advance", disabled)
    model = c.read(FIXED / "best.npz")

    def cost(noise):
        reward, bootstrap = online.window(
            actor, value, model, low, tables, scene, initial, jnp.zeros(4), noise
        )
        return (reward.sum(0) + bootstrap).mean()

    g = jax.jit(jax.grad(cost))(eps)
    assert np.linalg.norm(g) > 1e-8 and np.isfinite(g).all()


def test_forward_accounting_counts_replay_without_charging_a_second_collection():
    cfg = yaml.safe_load(Path("config/extended.yaml").read_text())
    steps = cfg["updates"]
    costs = {m: paired.costs(cfg, m, steps, 81920) for m in extended.METHODS}
    assert (
        costs["mappo"]["collected"]
        == costs["supermimic"]["collected"]
        == costs["direct"]["collected"]
    )
    assert costs["mabptt"]["collected"] == 81920
    assert costs["mabptt"]["imagined"] == costs["mappo"]["collected"]
    assert costs["supermimic"]["imagined"] == costs["direct"]["replayed"] == 1597440
    assert costs["supermimic"]["total"] == costs["direct"]["total"]


def test_published_extended_costs_selection_and_events():
    cfg = yaml.safe_load(Path("config/extended.yaml").read_text())
    results = json.loads((ROOT / "results.json").read_text())
    assert results["seed"] == extended.TEST_KEY
    assert results["tracking_sha256"] == paired.digest(world.LOW)
    assert results["frozen_sha256"] == paired.digest(FIXED / "best.npz")
    selected = paired.selections(SimpleNamespace(root=ROOT, world=FIXED), cfg)
    assert selected == results["selections"]
    for seed in cfg["seeds"]:
        start = []
        for m in extended.METHODS:
            folder = ROOT / m / str(seed)
            log = EventAccumulator(str(folder / "tensorboard")).Reload()
            records = log.Scalars("val/score")
            start.append(records[0].value)
            assert records[-1].step == 640
            assert (
                max(records, key=lambda x: x.value).step == selected[str(seed)][m]["full"]["step"]
            )
            if m in ("direct", "supermimic"):
                assert log.Scalars("actor/active")[-1].value == 1
                assert len(log.Scalars("critic/loss")) > 100
                assert log.Scalars("grad")[-1].value > 0
                with np.load(folder / "critic.npz") as archive:
                    assert int(archive["step"]) == selected[str(seed)][m]["full"]["step"]
            if m == "supermimic":
                assert log.Scalars("model/loss")[-1].value > 0
                with np.load(folder / "online.npz") as archive:
                    assert int(archive["step"]) == selected[str(seed)][m]["full"]["step"]
            for budget in extended.BUDGETS:
                entries = [
                    row
                    for row in results["rows"]
                    if row["method"] == m and row["seed"] == seed and budget in row["budgets"]
                ]
                assert (
                    len(entries) == 1
                    and entries[0]["step"] == selected[str(seed)][m][budget]["step"]
                )
        np.testing.assert_allclose(start, start[0], atol=1e-6)
    assert paired.statistics(results) == json.loads((ROOT / "summary.json").read_text())


def test_published_individual_episodes_diagnostics_and_videos():
    results = json.loads((ROOT / "results.json").read_text())
    movies = json.loads((ROOT / "movies.json").read_text())
    assert movies["test_seed"] == results["seed"]
    with np.load(ROOT / "episodes.npz") as table:
        assert table["safe"].shape == (len(results["rows"]), 4, extended.N)
        for i, row in enumerate(results["rows"]):
            for j, s in enumerate(extended.SUITES):
                assert int(table["safe"][i, j].sum()) == row[s]["safe"]
                assert int(table["success"][i, j].sum()) == row[s]["success"]
                if movies["seed"] == row["seed"] and "full" in row["budgets"]:
                    shot = movies["cases"][s]
                    event = shot["results"][row["method"]]
                    k = shot["index"]
                    assert event["first_tick"] == (
                        int(table["first"][i, j, k]) if table["success"][i, j, k] else None
                    )
                    assert event["violations"] == round(800 * float(table["collision"][i, j, k]))
    diagnostics = json.loads((ROOT / "diagnostics.json").read_text())
    with np.load(ROOT / "gradients.npz") as d:
        for i, s in enumerate(d["seeds"]):
            folder = ROOT / "supermimic" / str(s)
            for file, hash_code in diagnostics[str(s)]["sha256"].items():
                assert paired.digest(folder / f"{file}.npz") == hash_code
            for j, h in enumerate(d["horizons"]):
                actual, fixed, online_model = d["values"][i, j]
                record = diagnostics[str(s)][str(h)]
                for name, g in (("frozen", fixed), ("online", online_model)):
                    np.testing.assert_allclose(
                        sensitivity.agreement(actual, g)["mean"], record[name]["mean"]
                    )


def test_frozen_value_ablation_keeps_forward_path_and_cuts_between_windows():
    from pursuit.marl import imagine

    model = c.read(FIXED / "best.npz")
    net = c.actor_init(19)
    critic = c.network(jax.random.key(21), [100, 128, 128, 1], 0.1)
    scene = c.train_scene(jax.random.key(65), 4)
    tables = learning.read(world.LOW)[1]["tables"]
    x0 = imagine.initial(scene, tables)
    eps = jnp.zeros((c.H, 4, 3, 3))

    def objective(noise):
        r, _, terminal = imagine.rollout(net, model, scene, x0, noise, 10, critic=critic)
        return terminal[0].sum(), (r, terminal[-1])

    (_, (r, end)), grad = jax.jit(jax.value_and_grad(objective, has_aux=True))(eps)
    reference = imagine.rollout(net, model, scene, x0, eps, 10)
    np.testing.assert_allclose(r, reference, atol=1e-5)
    np.testing.assert_array_equal(end, 0.0)
    assert np.linalg.norm(grad[0]) > 1e-8
    np.testing.assert_array_equal(grad[10:], 0.0)


def test_published_frozen_value_ablation():
    main = json.loads((ROOT / "results.json").read_text())
    auxiliary = json.loads((ROOT / "value-results.json").read_text())
    for key in ("frozen_sha256", "seed", "suites", "count"):
        assert main[key] == auxiliary[key]
    with np.load(ROOT / "value-episodes.npz") as f:
        assert f["safe"].shape == (5, 4, extended.N)
        for i, row in enumerate(auxiliary["rows"]):
            folder = ROOT / "mabptt-value" / str(row["seed"])
            reference = ROOT / "mabptt" / str(row["seed"])
            cfg = json.loads((folder / "config.json").read_text())
            original = json.loads((reference / "config.json").read_text())
            assert cfg == dict(original, algorithm="mabptt-value")
            for name, field in (("best", "sha256"), ("critic", "critic")):
                assert paired.digest(folder / f"{name}.npz") == row[field]
                with np.load(folder / f"{name}.npz") as weights:
                    assert int(weights["step"]) == row["step"]
            events = EventAccumulator(str(folder / "tensorboard")).Reload()
            val = events.Scalars("val/score")
            old = EventAccumulator(str(reference / "tensorboard")).Reload().Scalars("val/score")
            assert val[0].value == old[0].value and [x.step for x in val] == [x.step for x in old]
            assert max(val, key=lambda x: x.value).step == row["step"]
            assert events.Scalars("critic/loss")[-1].step == 640
            assert int(f["safe"][i, :3].sum()) == row["primary"]["safe"]
