from types import SimpleNamespace

import numpy as np
import pytest

from scale_nav.rollout import Start, rollout, score
from scale_nav.teacher import Decision


class Policy:
    def reset(self, instruction, seed):
        self.calls = []
        assert instruction == "walk to the door"

    def act(self, rgb, previous):
        self.calls.append((rgb, previous))
        if len(self.calls) == 1:
            return Decision(np.array([0.35, 0.0, 0.0]), False, False)
        return Decision(None, True, False)


class Mesh:
    floor_y = 0.2

    def contains(self, point):
        return True

    def first_collision(self, path):
        return None

    def snap(self, point):
        return point

    def distance(self, a, b):
        return float(np.linalg.norm(a - b))


def run(policy, mesh, flight=None, steps=2):
    start = Start([0, 0.55, 0], [1, 0, 0, 0], 0.35, 70.0, "walk to the door", 0.0)
    camera = SimpleNamespace(rgb=lambda pos, rot, hfov: np.array(pos))
    return rollout(start, policy, camera, mesh, flight, seed=42, max_steps=steps)


def test_stop_and_issued_history():
    policy = Policy()
    out = run(policy, Mesh())
    assert out["termination"] == "model_stop"
    assert out["clipped_steps"] == 1
    np.testing.assert_allclose(policy.calls[0][1], [0, 0, 0])
    np.testing.assert_allclose(policy.calls[1][1], [0.18, 0, 0])
    np.testing.assert_allclose(policy.calls[1][0], [0, 0.55, -0.53], atol=1e-7)


def test_collision_terminates_at_first_hit():
    class Wall(Mesh):
        def first_collision(self, path):
            hits = np.where(path[:, 1] < -0.0045)[0]
            return int(hits[0]) if len(hits) else None

    def step(action):
        path = np.tile([0.0, 0.0, 0.35, np.pi / 2], (125, 1))
        path[:, 1] = np.arange(1, 126) * 0.001
        return path

    out = run(Policy(), Wall(), SimpleNamespace(step=step, reset=lambda p: p))
    assert out["termination"] == "collision"
    assert out["steps"] == 1
    assert out["path_length_m"] == pytest.approx(0.0045)
    assert out["commands"][0]["realized_delta3"][0] == pytest.approx(0.0045)


def test_no_oracle_stop():
    pytest.importorskip("awm.habitat_extensions.semantic_goal")
    task = {"goal_xyz": [0, 0.2, -0.3], "target_mode": "doorway", "target_contract": {}}
    mesh = Mesh()
    timed_out = run(Policy(), mesh, steps=1)
    success = run(Policy(), mesh)
    assert score(task, timed_out, mesh)["success"] is False
    assert score(task, success, mesh)["spl"] == pytest.approx(1)


def test_first_exit_prevents_tunnelling_across_thin_gaps():
    from scale_nav.rollout import first_contact

    class Gap(Mesh):
        def first_collision(self, path):
            return 1 if path[-1, 0] > 0.06 else None

    a = np.array([0.0, 0.0, 0.3, np.pi - 0.02])
    b = np.array([0.18, 0.0, 0.3, -np.pi + 0.01])
    hit, fraction = first_contact(Gap(), a, b)
    assert hit[0] == pytest.approx(0.06)
    assert hit[3] == pytest.approx(np.pi - 0.01)
    assert fraction == pytest.approx(1 / 3)
