"""Train PPO from random initialization on FLARE's unmodified suspended-load dynamics."""

import time
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from . import core


def schedule(name):
    _, cfg = core.config()
    if name in {"steady", "guard"}:
        cfg["policy"].update(init_noise_std=0.65)
        cfg["algorithm"].update(gamma=0.995, desired_kl=0.008, entropy_coef=0.001)
    return cfg


def shaped_reward(rewards, monitor, crash):
    # Preserve the environment's reward for publication. Only the guard learner sees this shaping.
    excess = ((monitor.angle - torch.pi / 3) / (torch.pi / 6)).clamp(0, 1)
    return (
        rewards
        + 0.08 * (monitor.arrivals & ~crash)
        - 0.3 * crash
        - 0.006 * excess.square()
    )


def train(args):
    begin = time.perf_counter()
    device = core.boot(args.seed)
    from rsl_rl.runners import OnPolicyRunner

    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    snapshots = out / "snapshots"
    snapshots.mkdir()
    writer = SummaryWriter(str(out / "tensorboard"), flush_secs=10)
    cfg = schedule(args.profile)
    cfg["runner"]["num_steps_per_env"] = args.steps
    cfg["runner"]["max_iterations"] = args.iterations
    cfg["seed"] = args.seed
    env = core.scene(args.envs, device)
    runner = OnPolicyRunner(env, cfg, device=device)
    alg = runner.alg
    alg.actor_critic.train()
    env.episode_length_buf.random_(0, int(env.max_episode_length))
    obs = env.get_observations()
    monitor = core.Monitor(env)
    metadata = dict(
        **vars(args),
        seconds_to_build=time.perf_counter() - begin,
        device=torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu",
        revisions=core.VERSIONS,
        torch=torch.__version__,
        training_steps=args.envs * args.steps * args.iterations,
    )
    core.write(out / "config.json", metadata)
    print(metadata, flush=True)
    stats = []
    guard = args.profile == "guard"
    if guard:
        # Alternate environments keep the previous command for one tick, except on reset.
        delay = torch.arange(args.envs, device=device) % 2 == 1
        ready = torch.zeros_like(delay)
        previous = torch.zeros_like(env.actions)
    torch.save(alg.actor_critic.actor.state_dict(), snapshots / "0.pt")
    for i in range(1, args.iterations + 1):
        start = time.perf_counter()
        counters = torch.zeros((args.steps, 6), device=device)
        with torch.inference_mode():
            for t in range(args.steps):
                actions = alg.act(obs, obs)
                if guard:
                    commands = torch.where(ready[:, None], previous, actions)
                    previous = actions
                else:
                    commands = actions
                obs, _, rewards, done, extras = env.step(commands)
                if guard:
                    ready = delay & ~done.bool()
                    objective = shaped_reward(rewards, monitor, env.crash_condition)
                else:
                    objective = rewards
                alg.process_env_step(objective, done, extras)
                counters[t] = torch.stack(
                    (
                        rewards.sum(),
                        monitor.arrivals.sum(),
                        env.crash_condition.sum(),
                        (monitor.angle > env.max_safe_cable_angle).sum(),
                        torch.linalg.vector_norm(env.base_lin_vel, dim=1).sum(),
                        monitor.angle.sum(),
                    )
                )
            alg.compute_returns(obs)
        value, policy = alg.update()
        reward, arrivals, crashes, unsafe, speed, angle = counters.sum(0).tolist()
        count = args.envs * args.steps
        delta = time.perf_counter() - start
        metrics = dict(
            reward=reward / args.envs,
            passing_rate=arrivals / (count * env.dt),
            crashes_per_kstep=1000 * crashes / count,
            unsafe=unsafe / count,
            speed=speed / count,
            angle_deg=float(np.rad2deg(angle / count)),
            value_loss=value,
            policy_loss=policy,
            action_std=alg.actor_critic.std.mean().item(),
            learning_rate=alg.learning_rate,
            sps=count / delta,
            seconds=time.perf_counter() - begin,
        )
        if not np.isfinite(list(metrics.values())).all():
            raise FloatingPointError(f"Non-finite metrics at {i} {metrics}")
        for name, x in metrics.items():
            writer.add_scalar("train/" + name, x, i)
        stats.append(dict(iteration=i, **metrics))
        if i % args.interval == 0 or i == args.iterations:
            torch.save(alg.actor_critic.actor.state_dict(), snapshots / f"{i}.pt")
            core.write(out / "history.json", stats)
            writer.flush()
        if i <= 3 or i % 10 == 0 or i == args.iterations:
            print(i, {k: round(v, 5) for k, v in metrics.items()}, flush=True)
    writer.close()
    core.write(
        out / "config.json", dict(**metadata, seconds=time.perf_counter() - begin)
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile", choices=("official", "steady", "guard"), default="official"
    )
    parser.add_argument("--envs", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=800)
    parser.add_argument("--interval", type=int, default=50)
    parser.add_argument("--output", type=Path, default=Path("outputs/run"))
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if (
        min(args.envs, args.steps, args.iterations, args.interval) < 1
        or (args.envs * args.steps) % 4
    ):
        parser.error("positive lengths and envs × steps divisible by four are required")
    train(args)


if __name__ == "__main__":
    main()
