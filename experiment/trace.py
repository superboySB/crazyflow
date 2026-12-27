"""Record the actual integration results. This callback never modifies or supplies actions."""

import json
import os
from pathlib import Path

import numpy as np


def attach(target):
    from imitate_sim_utils import TrajectoryAwareEnvWrapper, extract_robot_state

    folder = Path(target)
    original = TrajectoryAwareEnvWrapper.step
    traces = []
    steps = []
    limit = int(os.getenv("CF_MAX_ATTEMPTS", "0"))

    def reset(self):
        if limit and len(steps) >= limit:
            raise RuntimeError(f"Attempt budget exhausted ({limit}). Count as failure.")
        steps.append(0)
        return self.env.reset()

    TrajectoryAwareEnvWrapper.reset = reset

    def step(self, action):
        result = original(self, action)
        steps[-1] += 1
        physics = self.env.physics
        t = float(physics.data.time)
        if not traces or traces[-1][-1][0] >= t:
            traces.append([])
        _, position, _, _ = extract_robot_state(result.observation)
        traces[-1].append(
            (
                t,
                physics.data.qpos.copy(),
                physics.data.qvel.copy(),
                np.array(action),
                position.copy(),
                float(result.reward or 0),
            )
        )
        return result

    def save():
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "attempts.json").write_text(json.dumps(dict(steps=steps, limit=limit)) + "\n")
        for i, trace in enumerate(traces):
            cols = zip(*trace, strict=True)
            np.savez_compressed(
                folder / f"attempt-{i:03}.npz",
                **dict(
                    zip(
                        ("time", "qpos", "qvel", "action", "position", "reward"),
                        map(np.stack, cols),
                        strict=True,
                    )
                ),
            )

    TrajectoryAwareEnvWrapper.step = step
    return save
