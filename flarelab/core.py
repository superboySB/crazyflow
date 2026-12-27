"""Build the pinned Genesis environment and read FLARE's own configurations."""

import hashlib
import json
import os
from functools import partial
from pathlib import Path

import torch
import yaml

ROOT = Path("/deps/Flare")
OFFICIAL = ROOT / "logs/s1_waypoint_passing/model_800.pt"
VERSIONS = {
    "flare": "41f03b94f2f724205e5e24617010467aae2a3f98",
    "genesis": "382cf4ca12c0c142adcf2fa7675eef65caf0c661",
    "rsl_rl": "5f1c312ee9c676ed7b33affb7730b2a5379c0888",
}


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False, default=str) + "\n")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def config():
    d = ROOT / "config"
    cfg = yaml.safe_load((d / "envs/s1_env_config.yaml").read_text())
    learn = yaml.safe_load((d / "train/s1_train_config.yaml").read_text())
    return cfg, learn


def boot(seed):
    import genesis as gs

    if torch.cuda.is_available():
        device = "cuda:0"
        backend = gs.gpu
    else:
        import utils.mixer as mix

        device = "cpu"
        backend = gs.cpu
        # Upstream hardcodes CUDA twice. For CPU smoke tests change allocation only.
        mix.QuadXMixer = partial(mix.QuadXMixer, device=device)
    gs.init(backend=backend, seed=seed, logging_level="error")
    if device.startswith("cuda") and gs.backend == gs.cpu:
        raise RuntimeError(
            "Taichi selected CPU despite CUDA Torch. Check libcuda.so visibility."
        )
    return device


def scene(n, device, camera=False, viewer=False):
    from envs.scenario1_env import HoverEnv

    env, _ = config()
    if camera or viewer:
        env["env_cfg"].update(visualize_target=True, visualize_camera=camera)
    previous = Path.cwd()
    try:
        os.chdir(ROOT)
        sim = HoverEnv(n, **env, device=device, show_viewer=viewer)
        if camera:
            sim.cam.GUI = False
    finally:
        os.chdir(previous)
    return sim


def actor(path, device):
    if path == OFFICIAL:
        state = torch.load(path, map_location=device, weights_only=True)[
            "model_state_dict"
        ]
        return {
            k.removeprefix("actor."): v
            for k, v in state.items()
            if k.startswith("actor.")
        }
    return torch.load(path, map_location=device, weights_only=True)


def actions(weights, x):
    for idx in (0, 2, 4):
        x = torch.nn.functional.linear(
            x, weights[f"{idx}.weight"], weights[f"{idx}.bias"]
        )
        if idx != 4:
            x = x.tanh()
    return x


class Monitor:
    """Read pre-reset telemetry by observing the upstream arrival check, exactly once per step."""

    def __init__(self, env, details=False):
        self.sim = env
        self.original = env._at_target
        env._at_target = self.capture
        self.details = details
        self.arrivals = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)

    def capture(self):
        reached = self.original()
        self.arrivals.zero_()
        self.arrivals[reached] = True
        env = self.sim
        self.angle = env.cable_body_angle.clone()
        if self.details:
            self.pos = env.base_pos.clone()
            self.vel = env.base_lin_vel.clone()
            self.payload = env.payload_pos.clone()
            self.waypoint = env.commands.clone()
            self.next_goal = env.next_commands.clone()
            self.error = torch.linalg.vector_norm(env.rel_pos, dim=1)
        return reached
