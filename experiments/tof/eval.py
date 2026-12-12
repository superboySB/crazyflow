"""Closed-loop evaluation on new mixed-density maps. Count the first episode in every world."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from data import TEACHERS, config, teacher_params

from crazyflow.tof.env import ToFEnv
from crazyflow.tof.policy import act, load_policy


def make_evaluator(env, common_noise=False, state_policy=None):
    @jax.jit
    def evaluate(p, initial):
        def step(carry, _):
            s, active, score, steps, outcome = carry
            raw = act(p, s.obs) if state_policy is None else state_policy(p, s)
            bad = ~jnp.isfinite(raw).all(1)
            nxt, r = env.step(s, jnp.where(bad[:, None], 0.0, raw))
            bad |= ~jnp.isfinite(r.terminal_pos).all(1) | ~jnp.isfinite(r.reward)
            stop = active & (r.done | bad)
            # Outcomes: timeout=0, success=1, collision=2, unstable=3, nonfinite=4.
            code = jnp.select([bad, r.collision, r.instability, r.success], [4, 2, 3, 1], 0)
            return (
                nxt,
                active & ~stop,
                score + jnp.where(active & jnp.isfinite(r.reward), r.reward, 0.0),
                steps + active,
                jnp.where(stop, code, outcome),
            ), None

        zeros = jnp.zeros(env.num_envs, dtype=jnp.int32)
        start = initial, jnp.ones_like(zeros, dtype=bool), zeros.astype(float), zeros, zeros
        if common_noise:
            # A reset anywhere in the batch can consume an extra RNG split. Key the
            # original stochastic step by elapsed time to remove that dependency.
            def body(carry):
                i, (s, *fields) = carry
                s = s.replace(key=jax.random.fold_in(initial.key, i))
                return i + 1, step((s, *fields), None)[0]

            def active(carry):
                return (carry[0] < env.config.max_episode_steps) & carry[1][1].any()

            _, result = jax.lax.while_loop(active, body, (0, start))
        else:
            result, _ = jax.lax.scan(step, start, None, length=env.config.max_episode_steps)
        return result[2:]

    return evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--map-seed", type=int, default=6711)
    parser.add_argument("--seed", type=int, default=87)
    parser.add_argument("--worlds", type=int, default=1024)
    parser.add_argument("--teachers", action="store_true")
    parser.add_argument("--common-noise", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    env = ToFEnv(config(args.map_seed), args.worlds, jax.devices()[0].platform)
    initial = env.reset(jax.random.key(args.seed))
    evaluate = make_evaluator(env, args.common_noise)
    models = {file.stem: load_policy(file)[1] for file in sorted(args.models.glob("*.npz"))}
    if args.teachers:
        models.update({name: teacher_params(name) for name in TEACHERS})
    if not models:
        raise ValueError("no checkpoints")
    np.savez(
        args.output / "initial.npz",
        maps=np.asarray(initial.map_id),
        goal=np.asarray(initial.goal),
        position=np.asarray(initial.sim.states.pos),
        quat=np.asarray(initial.sim.states.quat),
    )
    (args.output / "args.json").write_text(json.dumps(vars(args), default=str, indent=2))
    for name, p in models.items():
        score, steps, outcome = jax.device_get(evaluate(p, initial))
        np.savez_compressed(args.output / f"{name}.npz", score=score, steps=steps, outcome=outcome)
        report = dict(
            zip(
                ("timeout", "success", "collision", "unstable", "invalid"),
                np.bincount(outcome, minlength=5).tolist(),
            )
        )
        report.update(
            episodes=len(score), mean_return=float(score.mean()), mean_steps=float(steps.mean())
        )
        (args.output / f"{name}.json").write_text(json.dumps(report, allow_nan=False))
        print(name, report)


if __name__ == "__main__":
    main()
