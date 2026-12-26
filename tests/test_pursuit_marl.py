"""Contracts for paired pursuit experiments and differentiable team credit."""

import csv
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from pursuit import learning, plant, policy, task
from pursuit.marl import common as c
from pursuit.marl import imagine, ppo, real, report, world

ROOT = Path("release/marl")


def test_gae_terminal_and_ppo_ratio():
    rewards = jnp.array([[1.0], [2.0], [3.0]])
    values = jnp.array([[0.4], [0.2], [0.1]])
    np.testing.assert_allclose(
        ppo.advantages(rewards, values, 1.0), [[5.6], [4.8], [2.9]], rtol=1e-6
    )
    net = c.actor_init(42)
    obs = jnp.ones((4, 3, c.OBS))
    mean = c.apply(net, obs)
    loss, kl = ppo.objective(net, obs, mean + 0.2, mean, jnp.ones(4), 0.2)
    assert np.isclose(float(kl), 0.0) and np.isclose(float(loss), -1.0)
    # A much likelier action must have its positive advantage clipped.
    loss, _ = ppo.objective(net, obs, mean, mean + 0.5, jnp.ones(4), 0.2)
    assert np.isclose(float(loss), -1.2)


def test_actor_cannot_read_occluded_truth():
    s = task.scenes(jax.random.key(1), 4)
    pos, vel = s.agents, jnp.zeros_like(s.agents)
    memory = jnp.full_like(s.target, 0.1)

    def view(q):
        e = (q, jnp.ones((4, 3), dtype=bool), memory)
        return c.observation(policy.roles(pos), pos, vel, e, s.cylinders)[0]

    obs = view(s.target)
    assert obs.shape == (4, 3, c.OBS)
    np.testing.assert_array_equal(obs, view(s.target + 0.5))


def test_world_is_one_agent_and_backprop_crosses_agents():
    model = c.read(ROOT / "world" / "best.npz")
    s = task.scenes(jax.random.key(9012), 4, 1.0)
    zero = jnp.zeros_like(s.agents)
    tables = learning.read(world.LOW)[1]["tables"]
    x = real.state(plant.initialize(tables, s.agents, zero, *s[3:]), zero)
    xi = real.domain(s)
    evader = c.reset(s)
    y, dp = world.transition(model, x, zero, xi)
    single, delta = world.transition(model, x[1, 1], zero[1, 1], xi[1, 1])
    np.testing.assert_allclose(y[1, 1], single, atol=1e-6)
    np.testing.assert_allclose(dp[1, 1], delta, atol=1e-6)

    def peer_decision(input_ref):
        p, z, q = imagine.transition(model, xi, s.agents, x, evader, s.cylinders, input_ref)
        features, base = c.observation(policy.roles(s.agents), p, z[..., :3], q, s.cylinders)
        return c.reference(base, c.apply(c.actor_init(3), features))[0, 1, 0]

    grad = jax.jit(jax.grad(peer_decision))(zero)
    assert np.all(np.isfinite(grad))
    assert np.linalg.norm(grad[0, 0]) > 1e-8
    np.testing.assert_array_equal(grad[1:], 0.0)


def test_every_checkpoint_selected_by_validation():
    cfg = yaml.safe_load(Path("config/marl.yaml").read_text())
    world_events = EventAccumulator(str(ROOT / "world" / "tensorboard")).Reload()
    with np.load(ROOT / "world" / "best.npz") as data:
        best = min(world_events.Scalars("model/position_rmse_10"), key=lambda x: x.value)
        assert best.step == int(data["step"])
        assert np.isclose(best.value, float(data["result"]))
    scores = json.loads((ROOT / "scores.json").read_text())
    full = json.loads((ROOT / "scores-full.json").read_text())
    assert full["horizon"] == c.H
    for key in (
        "world_sha256",
        "tracking_sha256",
        "seed",
        "suites",
        "count_per_suite",
        "initial_combined",
    ):
        assert full[key] == scores[key]
    assert scores["tracking_sha256"] == hashlib.sha256(world.LOW.read_bytes()).hexdigest()
    assert (
        scores["world_sha256"]
        == hashlib.sha256((ROOT / "world" / "best.npz").read_bytes()).hexdigest()
    )
    for seed in cfg["seeds"]:
        logs = []
        for method in (*report.METHODS, "mabptt-full"):
            folder = ROOT / method / str(seed)
            with (folder / "validation.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            expected = cfg["updates"] * cfg["batch"] * c.H
            assert int(rows[-1]["team_steps"]) == expected
            tb = EventAccumulator(str(folder / "tensorboard")).Reload()
            logs.append(tb.Scalars("val/score"))
            best = max(logs[-1], key=lambda x: x.value)
            np.testing.assert_allclose(
                [x.value for x in logs[-1]], [float(x["val/score"]) for x in rows]
            )
            np.testing.assert_allclose([x.step for x in logs[-1]], [int(x["step"]) for x in rows])
            elapsed = json.loads((folder / "timing.json").read_text())
            assert np.isclose(float(rows[-1]["total_s"]), elapsed["total_s"])
            with np.load(folder / "best.npz") as data:
                assert best.step == int(data["step"])
                assert np.isclose(best.value, float(data["result"]))
            conf = json.loads((folder / "config.json").read_text())
            assert conf["seed"] == seed and conf["algorithm"] == method
            assert seed in conf["seeds"]
            settings = dict(cfg)
            if method == "mabptt-full":
                settings["mabptt"] = dict(cfg["mabptt"], horizon=c.H)
            assert all(conf[k] == v for k, v in settings.items() if k != "seeds")
            results = full if method == "mabptt-full" else scores
            run = results["runs"][f"{method}/{seed}"]
            assert run["combined"]["episodes"] == report.N * len(report.SUITES)
            assert run["best_step"] == best.step
            assert run["combined"]["safe"] == sum(run[s]["safe"] for s in report.SUITES)
            assert run["sha256"] == hashlib.sha256((folder / "best.npz").read_bytes()).hexdigest()
        for events in logs[1:]:
            assert [e.step for e in logs[0]] == [e.step for e in events]
            np.testing.assert_allclose(logs[0][0].value, events[0].value, atol=1e-6)


def test_shared_imagined_episode_never_calls_real_step(monkeypatch):
    def disabled(*args, **kwargs):
        raise AssertionError("Simulator stepping inside imagined rollout")

    monkeypatch.setattr(plant, "advance", disabled)
    model = c.read(ROOT / "world" / "best.npz")
    tables = learning.read(world.LOW)[1]["tables"]
    s = c.train_scene(jax.random.key(347), 4)
    net = c.actor_init(111)
    inputs = (net, model, s, imagine.initial(s, tables), jnp.zeros((c.H, 4, 3, 3)))
    rewards = imagine.rollout(*inputs, 10)
    obs, central, _, _, ppo_reward = imagine.rollout(*inputs, 10, ppo=True)
    assert obs.shape == (c.H, 4, 3, c.OBS)
    assert central.shape == (c.H, 4, 3 * c.OBS + 4)
    full = imagine.rollout(*inputs, c.H)
    np.testing.assert_allclose(ppo_reward, rewards, atol=2e-6)
    np.testing.assert_allclose(full, rewards, atol=2e-6)
    np.testing.assert_allclose(central[0, :, 3 * c.OBS : -1], s.target[:, 0])
