"""Run the pinned upstream player. Bridge the skrl 2.1 API in memory and optionally log trials."""

import hashlib
import os
import sys
from pathlib import Path

CHECKSUM = "35d07838e4759491c69534e864229505da1a3f8f10372528b8b2bf5af4abba0e"


def adapt(path):
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != CHECKSUM:
        raise ValueError("Unexpected play.py version")
    code = source.decode()

    def replace(old, new):
        nonlocal code
        if code.count(old) != 1:
            raise ValueError(old)
        code = code.replace(old, new)

    replace(
        "runner.agent.load(resume_path)", "_restore(runner, args_cli.checkpoint, resume_path, env)"
    )
    replace(
        'runner.agent.set_running_mode("eval")',
        "runner.agent.enable_training_mode(False,apply_to_models=True)",
    )
    replace(
        "runner.agent.act(obs, timestep=0, timesteps=0)",
        "runner.agent.act(obs, env.state(), timestep=0, timesteps=0)",
    )
    replace(
        "log_dir = os.path.dirname(os.path.dirname(resume_path))",
        'log_dir = os.path.abspath(os.getenv("CF_OUTPUT","replay"))',
    )
    replace(
        "            # env stepping",
        "            actions = _action(obs,actions)\n            # env stepping",
    )
    replace("    env.close()", "    n_envs = env.num_envs\n    env.close()")
    replace(
        "\n    if env.num_envs == 1:\n        if args_cli.save_plots:",
        '\n    if n_envs == 1 and not os.getenv("CF_HORIZON"):\n        if args_cli.save_plots:',
    )
    replace(
        'env_cfg.seed = experiment_cfg["seed"]',
        'env_cfg.seed = experiment_cfg["seed"]\n    _configure(env_cfg)',
    )
    replace(
        "obs, _ = env.reset()",
        "obs, _ = _reset(env)\n    if _start(env,obs):\n        env.close()\n        return",
    )
    replace(
        "obs, _, _, _, _ = env.step(actions)",
        "obs, reward, term, timeout, _ = env.step(actions)\n            if _finish(env, reward, term, timeout):break",
    )
    return code


class Audit:
    def __init__(self):
        self.folder = Path(os.getenv("CF_OUTPUT", "replay"))
        self.steps = int(os.getenv("CF_HORIZON", 0))
        self.mass = float(os.getenv("CF_MASS", 1.4))
        self.data = []
        self.record = []
        self.probes = []
        self.capture = bool(os.getenv("CF_PROBE"))

    def restore(self, runner, name, path, env):
        self.override = None
        self.agent = runner.agent
        self.search = name == "search"
        if self.search:
            return
        if name == "geometric" or path.endswith(".json"):
            from experiment.control import Feedback

            self.override = Feedback(name, env.unwrapped.device)
        elif name != "initial":
            runner.agent.load(path)

    def action(self, obs, actions):
        import torch

        result = self.override.act(obs) if self.override else actions
        if self.capture and len(self.probes) < 64:
            self.probes.append(
                [
                    torch.cat([obs[agent][:16], result[agent][:16]], dim=1)
                    for agent in self.agent.possible_agents
                ]
            )
        return result

    def probe(self):
        import numpy as np
        import torch

        if not self.probes:
            return
        batch = (
            torch.stack([torch.cat(b, dim=0) for b in zip(*self.probes, strict=True)]).cpu().numpy()
        )
        tensors = {}
        if not self.override:
            actors = []
            for uid in self.agent.possible_agents:
                modules = self.agent.checkpoint_modules[uid]
                pre = modules["observation_preprocessor"].state_dict()
                layers = modules["policy"].state_dict()
                weights = [v for key, v in layers.items() if key.endswith((".weight", ".bias"))]
                assert len(weights) == 10
                actors.append([pre["running_mean"], pre["running_variance"], *weights])
            for i, shared in enumerate(zip(*actors, strict=True)):
                if not all(torch.equal(w, shared[0]) for w in shared):
                    raise ValueError("Expected the same policy for the three Falcons")
                tensors[f"w{i}"] = shared[0].detach().cpu().numpy()
        np.savez_compressed(
            self.folder / "probe.npz", obs=batch[..., :-5], command=batch[..., -5:], **tensors
        )

    def configure(self, cfg):
        if self.mass != 1.4:
            cfg.events.randomize_mass.params["mass_distribution_params"] = (self.mass, self.mass)
        if os.getenv("CF_FOCUS") == "1":
            cfg.viewer.eye = (3.2, -3.6, 2.9)
            cfg.viewer.lookat = (0.0, 0.0, 1.35)
        self.seed = cfg.seed
        if self.steps:
            cfg.debug_vis = False

    def reset(self, env):
        # skrl caches config.torch.key before Runner sets it. Preserve the native
        # training path but make held-out evaluation use the requested seed.
        self.cached_seed = int(env._seed)
        if not self.search:
            env._seed = self.seed
        self.reset_seed = int(env._seed)
        print("skrl reset seed", self.reset_seed, "cached", self.cached_seed)
        return env.reset()

    def start(self, env, obs):
        if not self.steps:
            return
        raw = env.unwrapped
        if self.search:
            from experiment.search import optimize

            optimize(raw, self.folder, self.seed, self.steps)
            return True
        masses = raw.robot.data.body_mass.torch[:, raw.robot.find_bodies("load_link")[0]]
        self.mass_range = [float(masses.min()), float(masses.max())]
        if any(abs(x - self.mass) > 1e-5 for x in self.mass_range):
            raise ValueError((self.mass, self.mass_range))
        print("Payload mass interval (kg)", self.mass_range, flush=True)
        self.goal = raw.pose_command_w.clone()
        self.dt = float(raw.step_dt)
        self.folder.mkdir(parents=True, exist_ok=True)

    def finish(self, env, reward, term, timeout):
        if self.override is not None and self.override.gain:
            self.override.reset_ended(next(iter(term.values())), next(iter(timeout.values())))
        if not self.steps:
            return False
        import json

        import numpy as np
        import torch

        def first(x):
            if isinstance(x, dict):
                x = next(iter(x.values()))
            return x.flatten()

        raw = env.unwrapped
        self.data.append(
            torch.stack(
                [
                    first(reward),
                    first(term),
                    first(timeout),
                    raw.metrics["position_error"],
                    raw.metrics["orientation_error"],
                ],
                dim=-1,
            )
        )
        m = min(12, raw.num_envs)
        self.record.append(
            torch.cat(
                (
                    raw.load_position[:m],
                    raw.load_orientation[:m],
                    raw.drone_positions[:m].reshape(m, -1),
                    raw.drone_orientations[:m].reshape(m, -1),
                ),
                dim=-1,
            )
        )
        if len(self.data) < self.steps:
            return False
        self.probe()
        table = torch.stack(self.data).cpu().numpy()
        if not np.isfinite(table).all():
            raise FloatingPointError("Non-finite rollout")
        scores, done, limit, position, angle = table.transpose(2, 0, 1)
        live = np.cumsum(done + limit, axis=0) == 0
        mask = np.concatenate([np.ones_like(live[:1]), live[:-1]], axis=0)
        survival = ~np.any((done > 0) & mask, axis=0)
        indices = mask.sum(axis=0) - 1
        k = np.arange(len(survival))
        pos, ang = position[indices, k], angle[indices, k]
        success = (
            survival & (pos < raw.cfg.goal_achieved_range) & (ang < raw.cfg.goal_achieved_ori_range)
        )
        total = (scores * mask).sum(axis=0)
        np.savez_compressed(
            self.folder / "trials.npz",
            goal=self.goal.cpu().numpy(),
            score=total,
            alive=survival,
            length=indices + 1,
            final_m=pos,
            final_rad=ang,
            success=success,
            pose=torch.stack(self.record).cpu().numpy(),
            error=table[:, :m, 3:],
            reward=table[:, :m, 0],
        )
        row = dict(
            seed=self.seed,
            reset_seed=self.reset_seed,
            mass_range=self.mass_range,
            mass=self.mass,
            dt=self.dt,
            envs=len(total),
            steps=self.steps,
            reward=float(total.mean()),
            fraction=float(mask.mean()),
            survival=float(survival.mean()),
            success=float(success.mean()),
            position=float(pos.mean()),
            angle=float(ang.mean()),
        )
        print("RESULT", row, flush=True)
        (self.folder / "summary.json").write_text(json.dumps(row, indent=2) + "\n")
        return True


if __name__ == "__main__":
    src = Path(sys.argv.pop(1))
    sys.argv[0] = str(src)
    audit = Audit()
    namespace = dict(
        __name__="__main__",
        __file__=str(src),
        _restore=audit.restore,
        _action=audit.action,
        _start=audit.start,
        _reset=audit.reset,
        _finish=audit.finish,
        _configure=audit.configure,
    )
    exec(compile(adapt(src), str(src), "exec"), namespace)
