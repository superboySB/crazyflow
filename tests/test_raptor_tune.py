"""Controller equivalence, split hygiene, scoring and reproducibility of CTBR tuning."""

import csv
import json
from argparse import Namespace
from dataclasses import replace
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from raptor import evaluate, plant, tune

ROOT = Path("release/ctbr")


def read_csv(path):
    with path.open() as fp:
        return list(csv.DictReader(fp))


def test_controller_batch_matches_original_and_scalar_calls():
    p, _ = plant.load()
    offsets = jnp.array([[0.065, -0.04, 0.01], [-0.02, 0.025, 0.014], [0.02, 0.04, -0.05]])
    x, _ = plant.initial(p, offsets, offsets * 1.5)
    x = x._replace(vel=offsets * 4)
    target = jnp.broadcast_to(jnp.array([0.01, -0.02, 1.03, 0.03, -0.1, 0.01]), (3, 6))
    # Original law with shared XY/Z feedback coefficients, including all saturations.
    rot = np.asarray(plant.attitude(x))
    acc = np.clip(
        22 * np.clip(target[:, :3] - x.pos, -0.5, 0.5)
        + 6.5 * np.clip(target[:, 3:] - x.vel, -1.0, 1.0)
        + 0.48 * x.vel,
        -10.0,
        10.0,
    )
    acc[:, 2] += 9.81
    local = np.einsum("bji,bj->bi", rot, acc / np.linalg.norm(acc, axis=-1, keepdims=True))
    rates = np.column_stack(
        (
            -13 * local[:, 1] + 6.8 * rot[:, 2, 1],
            13 * local[:, 0] - 6.8 * rot[:, 2, 0],
            -2 * np.arctan2(rot[:, 1, 0], rot[:, 0, 0]),
        )
    )
    thrust = acc[:, 2] / np.maximum(0.68, rot[:, 2, 2])
    expected = np.column_stack(
        (
            np.clip(rates, [-8.0, -8.0, -2.0], [8.0, 8.0, 2.0]),
            np.clip(thrust, 2.81, 16.81) * float(p["mass"]),
        )
    )
    np.testing.assert_allclose(plant.ctbr(p, x, target), expected, atol=1e-6)
    gains = tune.decode(tune.encode(plant.CTBR_DEFAULT) + np.array([0.0, -0.2, 0.5])[:, None])
    rows = plant.ctbr(p, x, target, gains)
    for i, gain in enumerate(gains):
        np.testing.assert_allclose(rows[i], plant.ctbr(p, x, target, gain)[i], atol=1e-6)
    np.testing.assert_allclose(rows[0], expected[0], atol=1e-6)


def test_split_determinism_and_lag_pairing():
    assert len({tune.VALIDATION_SEED, tune.AUDIT_SEED, tune.ABLATION_SEED}) == 3
    mixed = tune.scenarios(tune.ABLATION_SEED, 64)
    assert mixed == tune.scenarios(tune.ABLATION_SEED, 64)
    assert mixed != tune.scenarios(tune.AUDIT_SEED, 64)
    clean = tune.scenarios(tune.ABLATION_SEED, 64, clean=True)
    assert [replace(c, group="immediate", obs=0, send=0, vel=0) for c in mixed] == clean
    assert {c.obs for c in mixed} == {0, 10}
    assert {c.send for c in mixed} == {0, 10}
    assert {c.vel for c in mixed} == {0, 10, 20}
    assert all(c.hz == 100 and c.drop == 0 for c in mixed)


def test_long_delay_changes_are_isolated():
    worlds = tune.transfer_worlds("Long delay", 64)
    changed = tune.transfer_worlds("Long + motors", 64)
    original = tune.transfer_worlds("Mixed", 64)
    for case, slower, base in zip(worlds, changed, original, strict=True):
        assert replace(case, up=slower.up, down=slower.down, group=slower.group) == slower
        assert replace(case, obs=base.obs, send=base.send, vel=base.vel, group=base.group) == base
    assert {c.obs for c in worlds} == {0, 10, 20}
    assert {c.send for c in worlds} == {0, 10, 20}
    assert {c.vel for c in worlds} == {0, 10, 20, 30, 40}


def test_penalty_matches_evaluation_including_midflight_failure():
    pos = np.zeros((1800, 3, 3), np.float32)
    pos[:600] = 100.0
    pos[600:, :, 0] = 0.2
    valid = np.ones((1800, 3), bool)
    valid[1200:, 1] = False
    valid[20:, 2] = False
    data = dict(
        pos=pos,
        target=np.zeros_like(pos),
        valid=valid,
        completed=valid[-1],
        sat=np.zeros((3, 4)),
        change=np.zeros((3, 4)),
    )
    scores, ok = tune.penalty(data)
    np.testing.assert_allclose(scores, [20.0, 100 * np.sqrt(0.52), 100.0])
    np.testing.assert_allclose(scores, [evaluate.metrics(data, i)["penalty_cm"] for i in range(3)])
    np.testing.assert_array_equal(ok, [True, False, False])


def test_gain_file_rejects_bad_shape_order_or_values(tmp_path):
    path = tmp_path / "bad.json"
    for gains, order in (
        ([0.0] * 7, tune.NAMES),
        ([0.0] * 8, tune.NAMES[::-1]),
        ([1.0] * 7 + [float("inf")], tune.NAMES),
    ):
        path.write_text(json.dumps(dict(gains=gains, order=order)))
        with pytest.raises(ValueError):
            tune.load_gains(path)


def test_factorial_subsets():
    g = np.array(plant.CTBR_DEFAULT, dtype=np.float32)
    tuned = 2 * g
    choices = tune.variants(tuned, 3 * g)
    np.testing.assert_array_equal(choices["PVA"], tuned)
    np.testing.assert_array_equal(choices["Instant"], 3 * g)
    for name in ("P", "V", "A"):
        subset = choices[name]
        complement = choices["PVA".replace(name, "")]
        np.testing.assert_array_equal(np.maximum(subset, complement), tuned)
        np.testing.assert_array_equal(np.minimum(subset, complement), g)
    assert choices["PVA w/o ff"][4] == 0 and choices["PVA"][4] == tuned[4]


@pytest.mark.parametrize("sub", ["", "instant"])
def test_release_selection_and_events(sub):
    path = ROOT / sub
    config = json.loads((path / "config.json").read_text())
    assert config["no_delay"] == bool(sub)
    assert config["physics"] == evaluate.PHYSICS and config["frames"] == evaluate.FRAMES
    rows = read_csv(path / "curve.csv")
    pick = min(rows, key=lambda r: float(r["penalty_cm"]))
    released = json.loads((path / "best.json").read_text())
    assert int(pick["seed"]) == released["seed"] and int(pick["step"]) == released["step"]
    np.testing.assert_array_equal(
        tune.load_gains(path / "best.json"),
        np.array([pick[k] for k in tune.NAMES], dtype=np.float32),
    )
    for seed in config["seeds"]:
        records = [r for r in rows if int(r["seed"]) == seed]
        events = EventAccumulator(str(path / "tensorboard" / str(seed))).Reload()
        valid = events.Scalars("valid/penalty_cm")
        assert [v.step for v in valid] == list(range(config["steps"] + 1))
        np.testing.assert_allclose(
            [v.value for v in valid], [float(r["penalty_cm"]) for r in records], rtol=1e-6
        )
        np.testing.assert_allclose([float(records[0][k]) for k in tune.NAMES], plant.CTBR_DEFAULT)


def test_paired_report():
    path = ROOT / "ablation"
    paired, summary = read_csv(path / "paired.csv"), read_csv(path / "summary.csv")
    assert len(summary) == 40
    for record in summary:
        rows = [r for r in paired if r["condition"] == record["condition"]]
        assert len(rows) == int(record["flights"])
        model = record["model"]
        scores = np.array([float(r[f"{model}_cm"]) for r in rows])
        delta = scores - np.array([float(r["Default_cm"]) for r in rows])
        assert int(record["complete"]) == sum(int(r[f"{model}_complete"]) for r in rows)
        np.testing.assert_allclose(float(record["penalty_cm"]), scores.mean(), atol=1e-12)
        np.testing.assert_allclose(float(record["delta_cm"]), delta.mean(), atol=1e-12)


def test_replay_audit_in_simulator():
    """Actually refly the first four paired worlds, including the default controller."""
    seed = json.loads((ROOT / "best.json").read_text())["seed"]
    audit = read_csv(ROOT / "audit.csv")
    gains = np.stack([plant.CTBR_DEFAULT, tune.load_gains()])
    costs, completed = tune.Evaluator(8)(gains, tune.scenarios(tune.AUDIT_SEED, 4))
    for i, model in enumerate(("default", str(seed))):
        rows = [r for r in audit if r["model"] == model][:4]
        np.testing.assert_array_equal(completed[i], [int(r["complete"]) for r in rows])
        np.testing.assert_allclose(costs[i], [float(r["penalty_cm"]) for r in rows], atol=0.02)


def test_cem_does_not_use_validation_results_to_update_proposals():
    options = Namespace(population=8, worlds=6, no_delay=False, steps=4)
    validation = tune.scenarios(tune.VALIDATION_SEED, 5)

    def run(negate_validation):
        samples = []

        def evaluator(gains, cases):
            if cases is validation:
                score = (-1 if negate_validation else 1) * gains[:, 0]
            else:
                samples.append(cases[0].name)
                score = np.sum((gains - 1.3 * np.array(plant.CTBR_DEFAULT)) ** 2, axis=1)
            values = np.broadcast_to(score[:, None], (len(gains), len(cases)))
            return values, np.ones(values.shape, dtype=bool)

        records = list(tune.cem(31, evaluator, validation, options))
        assert len(set(samples)) == options.steps
        return np.array([[row[k] for k in tune.NAMES] for row in records])

    positive = run(False)
    np.testing.assert_allclose(positive[0], plant.CTBR_DEFAULT)
    assert not np.array_equal(positive[0], positive[-1])
    np.testing.assert_array_equal(positive, run(True))
