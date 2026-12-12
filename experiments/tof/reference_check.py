"""Check the compiled scorer against the upstream Python episode loop."""

import argparse

import jax
import numpy as np
from data import config
from eval import make_evaluator

from crazyflow.tof.env import ToFEnv
from crazyflow.tof.evaluate import rollout
from crazyflow.tof.policy import act, load_policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="outputs/confirm/ppo-21-bc.npz")
    args = parser.parse_args()
    env = ToFEnv(config(6711), 16, "cpu")
    _, policy = load_policy(args.checkpoint)
    print("compare", jax.devices())
    scores, lengths, outcomes = jax.device_get(
        make_evaluator(env)(policy, env.reset(jax.random.key(87)))
    )
    report, _ = rollout(lambda x: act(policy, x), env, seed=87, record_trajectories=False)
    expected = np.array(
        [
            ["timeout", "success", "collision", "unstable", "nonfinite"].index(e["outcome"])
            for e in report["per_episode"]
        ]
    )
    print("native outcomes", expected, "batch outcomes", outcomes)
    print("matches", (expected == outcomes).sum(), len(expected))
    print("length delta", np.array([e["steps"] for e in report["per_episode"]]) - lengths)
    print("native avg", report["mean_return"], "batch avg", scores.mean())

    np.testing.assert_array_equal(outcomes, expected)
    np.testing.assert_array_equal(lengths, [e["steps"] for e in report["per_episode"]])
    np.testing.assert_allclose(scores.mean(), report["mean_return"], atol=1.0e-4)


if __name__ == "__main__":
    main()
