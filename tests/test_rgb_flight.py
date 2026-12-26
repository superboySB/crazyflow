"""Check batched stopping, actuator replay and timestamp alignment at 150 Hz."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from crazyflow import physics as ph
from rgb_yopo import evaluate, flight, model, planner, world

SPEED = 2.4
TOLERANCE = 0.9
SECONDS = 1.2


@pytest.fixture(scope="module")
def episodes():
    # Fix the head to isolate the actuators and stopping logic from training.
    params = {k: v for k, v in model.initialize(27).items() if k in ("rgb", "plan")}
    params["plan"]["head"]["w"].fill(0)
    start = np.tile(np.array([0, 0, 1.6], "f"), (4, 1))
    goal = start.copy()
    goal[:, 0] = [0.9197, 6, 7, 1.25]
    boxes = np.zeros((4, 1, 9), "f")
    boxes[:, 0, 3:6] = [0.25, 5, 5]
    boxes[:, 0, 0] = [11, 0.435, 11, 0.70]
    steps = flight.make_step(SPEED, "ray", "rgb")
    traces = list(flight.rollout(steps, params, start, goal, boxes, boxes, SECONDS, TOLERANCE))
    return traces, boxes


def test_first_terminal_tick_per_world(episodes):
    traces, boxes = episodes
    assert [t["result"] for t in traces] == ["success", "collision", "timeout", "collision"]
    counts = [len(t["ticks"]) for t in traces]
    assert counts[0] < counts[1] < counts[3] < counts[2] == round(SECONDS / ph.H)
    assert counts[0] % ph.TICKS != 0 and counts[1] % ph.TICKS != 0
    for i, trace in enumerate(traces):
        ticks, n = trace["ticks"], counts[i]
        touch = boxes[i, 0, 0] - boxes[i, 0, 3] - world.RADIUS
        distance = np.linalg.norm(trace["goal"] - ticks[:, :3], axis=-1)
        assert (distance[:-1] > TOLERANCE).all() and (ticks[:-1, 0] < touch).all()
        assert (ticks[-1, 0] >= touch) == (i in (1, 3))
        # World 3 reaches the goal on the same tick as contact. Contact wins.
        assert (distance[-1] <= TOLERANCE) == (i in (0, 3))
        captured = np.r_[np.arange(0, n, flight.SUBSTEPS * ph.TICKS), n]
        np.testing.assert_allclose(trace["time"], captured * ph.H, atol=1e-7)
        np.testing.assert_array_equal(trace["state"][1:], ticks[captured[1:] - 1, :17])
        np.testing.assert_allclose(trace["clearance"], touch - trace["state"][:, 0], atol=2e-6)
        summary = evaluate.metrics(trace)
        assert summary["seconds"] == pytest.approx(n * ph.H)
        assert summary["final_m"] == pytest.approx(distance[-1])
        assert summary["clearance_m"] == pytest.approx(touch - ticks[:, 0].max(), abs=2e-6)


def test_replay_every_physics_tick_from_held_commands(episodes):
    traces, _ = episodes
    initial = np.stack([t["state"][0] for t in traces])
    commands = np.broadcast_to(ph.HOVER, (round(SECONDS / ph.H), len(traces), 4)).copy()
    for i, trace in enumerate(traces):
        n = len(trace["ticks"])
        assert len(trace["ctbr"]) == (n + ph.TICKS - 1) // ph.TICKS
        commands[:n, i] = np.repeat(trace["ctbr"], ph.TICKS, axis=0)[:n]

    def tick(state, command):
        domain = jnp.tile(jnp.array([1.0, 0, 0, 0]), (len(traces), 1))
        new = ph.tick(state, command, domain)
        return new, new

    _, replay = jax.lax.scan(tick, initial, commands)
    for i, trace in enumerate(traces):
        ticks = trace["ticks"]
        np.testing.assert_allclose(replay[: len(ticks), i], ticks[:, :17], atol=3e-5, rtol=1e-5)


def test_reference_matches_executed_fraction_of_selected_curve(episodes):
    traces, _ = episodes
    ratio = SPEED / planner.SPEED
    scale = np.array([1, ratio, ratio**2])[:, None]
    for trace in traces:
        ref, time = trace["reference"], trace["time"]
        selected = trace["endpoints"][np.arange(len(time)), trace["choice"]]
        # Decode physical endpoint states into world coordinates, then evaluate
        # at each logged time including the final partial planning interval.
        end = selected @ np.asarray(ph.rotation(trace["state"])).mT
        end[:, 0] += ref[:, 0]
        boundary = np.concatenate((ref[:-1] / scale, end[:-1] / scale), axis=1)
        expected = (planner.weights(np.diff(time) * ratio) @ boundary) * scale
        np.testing.assert_allclose(ref[1:], expected, atol=1e-5)
