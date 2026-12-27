"""Use identical sequences of target points and apply optional physical disturbances."""

import numpy as np
import torch

from . import core

VALID = 79421
TEST = 861702
FILM = 557321
GUST = 0.32


def routes(key, n):
    generator = np.random.default_rng(key)
    return generator.uniform(
        (-1.5, -1.5, 0.5), (1.5, 1.5, 1.5), size=(n, 160, 3)
    ).astype("float32")


class Challenge:
    def __init__(self, env, route, scenarios):
        self.env = env
        self.monitor = core.Monitor(env, details=True)
        self.route = torch.as_tensor(route, device=env.device)
        self.slot = torch.arange(env.num_envs, device=env.device) % len(self.route)
        self.index = torch.zeros_like(self.slot)
        self.sample = env._resample_commands
        env._resample_commands = self.resample
        self.lag = torch.tensor(
            [s in ("lag", "combined") for s in scenarios], device=env.device
        )
        self.force = torch.tensor(
            [s in ("gust", "combined") for s in scenarios], device=env.device
        )
        self.stress = "gust" in scenarios or "combined" in scenarios
        self.previous = torch.zeros_like(env.actions)
        self.t = 0

    def resample(self, ids):
        self.sample(ids)
        self.env.next_commands[ids] = self.route[
            self.slot[ids], self.index[ids] % self.route.shape[1]
        ]
        self.index[ids] += 1

    def reset(self):
        # OnPolicyRunner and the official evaluation script each call reset once.
        self.env.reset()
        return self.env.reset()[0]

    def step(self, actions):
        if self.stress:
            theta = (self.t // 90) * np.pi + 0.35
            direction = actions.new_tensor([np.cos(theta), np.sin(theta), 0.0])
            force = self.force[:, None, None] * (GUST * direction)
            self.env.drone.solver.apply_links_external_force(
                force, links_idx=[self.env.drone.COM_link_idx]
            )
        command = (
            torch.where(self.lag[:, None], self.previous, actions)
            if self.t
            else actions
        )
        self.previous = actions
        self.t += 1
        return self.env.step(command)


class Batch:
    """Group matrix products by policy, preserving the input order of the environments."""

    def __init__(self, actors):
        self.members = len(actors)
        self.weights = {
            k: torch.stack([actor[k] for actor in actors]) for k in actors[0]
        }

    def __call__(self, x):
        x = x.reshape(self.members, -1, x.shape[-1])
        for idx in (0, 2, 4):
            w = self.weights[f"{idx}.weight"]
            b = self.weights[f"{idx}.bias"]
            x = torch.bmm(x, w.transpose(1, 2)) + b[:, None]
            if idx != 4:
                x = x.tanh()
        return x.reshape(-1, 4)


@torch.no_grad()
def assess(actors, conditions, device, n, key, frames=1500):
    policy = Batch(actors)
    scenarios = [c for _ in actors for c in conditions for _ in range(n)]
    total = len(scenarios)
    env = core.scene(total, device)
    run = Challenge(env, routes(key, n), scenarios)
    read = run.monitor
    x = run.reset()
    alive = torch.ones(total, dtype=torch.bool, device=device)
    tally = {
        k: torch.zeros(total, device=device)
        for k in (
            "passes",
            "reward",
            "seconds",
            "speed",
            "tilt_deg",
            "peak_deg",
            "unsafe",
            "distance",
        )
    }
    # Test probes sample the exact RPM argument sent to Genesis before integration.
    probes = {name: [] for name in ("observations", "angular_velocity", "rpm")}
    if key == TEST:
        apply = env.drone.set_propellels_rpm

        def sample(tensor):
            return tensor.reshape(len(actors), -1, tensor.shape[-1])[
                :, : min(n, 8)
            ].clone()

        def probe_rpm(rpm):
            if (run.t - 1) % 25 == 0:
                probes["rpm"].append(sample(rpm))
            return apply(rpm)

        env.drone.set_propellels_rpm = probe_rpm
    for t in range(frames):
        command = policy(x)
        if key == TEST and t % 25 == 0:
            probes["observations"].append(sample(x))
            probes["angular_velocity"].append(sample(env.drone.get_ang()))
        x, _, r, done, _ = run.step(command)
        tally["passes"] += alive & read.arrivals & ~env.crash_condition
        tally["reward"] += alive * r
        tally["seconds"] += alive * env.dt
        tally["distance"] += alive * read.error
        angle = read.angle.rad2deg() * alive
        tally["peak_deg"] = torch.maximum(tally["peak_deg"], angle)
        tally["unsafe"] += angle > 75
        tally["tilt_deg"] += angle
        tally["speed"] += alive * torch.linalg.vector_norm(read.vel, dim=1)
        alive &= ~done.bool()
    tally["survive"] = alive.float()
    length = (tally["seconds"] / env.dt).round().clamp(min=1)
    for metric in ("distance", "speed", "unsafe", "tilt_deg"):
        tally[metric] /= length
    tally["score"] = tally["passes"] + 2 * tally["survive"] - tally["unsafe"]
    raw = {
        k: v.reshape(len(actors), len(conditions), n).cpu().numpy()
        for k, v in tally.items()
    }
    if not all(np.isfinite(v).all() for v in raw.values()):
        raise FloatingPointError("Non-finite physical telemetry")
    return raw, {
        k: torch.stack(items, dim=1).cpu().numpy()
        for k, items in probes.items()
        if items
    }
