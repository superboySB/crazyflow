"""Optimize a shared local controller in the unmodified three-Falcon environment."""

import json
import os
import time

import numpy as np

from .control import START, Feedback

LOW = np.array([1.6, 1.5, 2.0, 1.7, 0.04, 0.2, 0.22, 0.22, -0.4, -0.5, -1.0, 0.3])
HIGH = np.array([12.0, 8.0, 13.0, 8.0, 0.46, 0.68, 1.15, 1.35, 4.0, 4.0, 1.0, 1.6])
SCALE = np.array([1.5, 1.1, 2.0, 1.0, 0.08, 0.12, 0.2, 0.23, 0.8, 0.9, 0.3, 0.25])


def update(candidates, scores, mean, std):
    elite = candidates[np.argsort(scores)[-len(candidates) // 4 :]]
    center = np.clip(0.25 * mean + 0.75 * elite.mean(0), LOW, HIGH)
    spread = np.maximum(0.45 * std + 0.55 * elite.std(0), 0.08 * SCALE)
    return center, spread


def optimize(env, folder, seed, horizon):
    import torch
    from torch.utils.tensorboard import SummaryWriter

    cfg = env.cfg
    n = env.num_envs
    rounds = int(os.environ.get("CF_GENERATIONS", 60))
    count = int(os.environ.get("CF_POPULATION", 32))
    if count < 8 or n % count or rounds < 1 or horizon < 1:
        raise ValueError("Expected at least 8 candidates and equal group sizes.")
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    config = dict(
        seed=seed, envs=n, generations=rounds, horizon=horizon, population=count, start=list(START)
    )
    with (folder / "config.json").open("x") as file:
        json.dump(config, file, indent=2)
    writer = SummaryWriter(str(folder))
    start = time.monotonic()
    mean = np.array(START)
    std = SCALE.copy()
    actor = Feedback("geometric", env.device)

    @torch.inference_mode()
    def evaluate(population):
        actor.params = torch.as_tensor(
            np.tile(population, (n // len(population), 1))[:, None, :],
            device=env.device,
            dtype=torch.float32,
        )
        observations, _ = env.reset()
        alive = torch.ones(n, device=env.device, dtype=torch.bool)
        score = torch.zeros(n, device=env.device)
        for _ in range(horizon):
            observations, rewards, term, timeout, _ = env.step(actor.act(observations))
            first = cfg.possible_agents[0]
            score += rewards[first].flatten() * alive
            alive &= ~(term[first].flatten() | timeout[first].flatten())
        pos = env.metrics["position_error"]
        rad = env.metrics["orientation_error"]
        reached = alive & (pos < cfg.goal_achieved_range) & (rad < cfg.goal_achieved_ori_range)
        metrics = (
            torch.stack((score, alive, reached), dim=-1)
            .reshape(-1, len(population), 3)
            .mean(0)
            .cpu()
            .numpy()
        )
        if not np.isfinite(metrics).all():
            raise FloatingPointError(metrics)
        return metrics.T

    best = -np.inf
    for i in range(1, rounds + 1):
        samples = np.clip(rng.normal(mean, std, size=(count, len(START))), LOW, HIGH)
        samples[0] = mean
        rewards, alive, goal = evaluate(samples)
        mean, std = update(samples, rewards, mean, std)
        row = dict(
            train_return=rewards.mean(),
            train_alive=alive.mean(),
            train_target=goal.mean(),
            spread=np.mean(std / SCALE),
        )
        if i == 1 or i % 6 == 0 or i == rounds:
            valid = evaluate(mean[None, :])[:, 0]
            row.update(valid_return=valid[0], valid_alive=valid[1], valid_target=valid[2])
            if valid[0] > best:
                best = float(valid[0])
                (folder / "best.json").write_text(
                    json.dumps(dict(parameters=mean.tolist(), generation=i, score=best), indent=2)
                    + "\n"
                )
        metrics = {k: float(v) for k, v in row.items()}
        for key, value in metrics.items():
            writer.add_scalar(key, value, i)
        writer.flush()
        with (folder / "scores.jsonl").open("a") as file:
            print(
                json.dumps(
                    dict(
                        generation=i,
                        parameters=mean.tolist(),
                        seconds=time.monotonic() - start,
                        **metrics,
                    )
                ),
                file=file,
            )
        print("SEARCH", i, metrics, flush=True)
    writer.close()
