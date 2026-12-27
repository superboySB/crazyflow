"""Build optional parity fixtures with a few verified upstream PyTorch functions."""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path
from types import SimpleNamespace as NS
from urllib.request import urlopen

import numpy as np
import torch

N = 1024
torch.manual_seed(20261227)
SOURCE = "SimpleFlight/f5ae8fc3689edc7c982e07cbfd587eeeab72f279"
TRAJ = "omni_drones/envs/utils/"
MATH = TRAJ + "math_utils"
RADIUS = 0.7
POLY = "d1c4cf45c02ccdf14cd259025cbf8cce95ff4526d7da54afe1cf749d1159185c"
STAR = "79ace0b23d24bf4468f2e894cb4dee53032f00d1b205efc631a8e6597b495688"


def nodes(path, checksum, name):
    url = f"https://raw.githubusercontent.com/thu-uav/{SOURCE}/{path}.py"
    with urlopen(url, timeout=50) as stream:
        content = stream.read()
    if hashlib.sha256(content).hexdigest() != checksum:
        raise RuntimeError(path)
    return next(
        f for f in ast.walk(ast.parse(content)) if isinstance(f, ast.FunctionDef) and f.name == name
    )


def function(node, **values):
    node.decorator_list = []
    env = dict(torch=torch, np=np, **values)
    exec(compile(ast.Module(body=[node], type_ignores=[]), "<verified>", "exec"), env)
    return env[node.name]


def statements(node, lo, hi, env):
    block = [s for s in node.body if lo <= s.lineno <= hi]
    exec(compile(ast.Module(body=block, type_ignores=[]), "<verified>", "exec"), env)


def paths():
    polyder = function(
        nodes(MATH, "17bdd03006bce49fddcb87055f12be29da98b2a8f1f5f574b58a6516213d3400", "polyder")
    )
    matrix = function(
        nodes(TRAJ + "chained_polynomial", POLY, "deriv_fitting_matrix"), mu=NS(polyder=polyder)
    )
    a = NS(num_trajs=N, degree=5, device="cpu")
    h = 1.5 + torch.rand(N) * 2.5
    b = torch.rand(N, 6) * 4.0 - 2.0
    b[:, [0, 3]] = 0.0
    c = torch.linalg.solve(matrix(a, h).double(), b.double()[..., None]).squeeze(-1)
    t = h * torch.rand(N)
    poly = (c * t.double()[:, None] ** torch.arange(6)).sum(-1).float()
    rad = RADIUS
    theta = torch.arange(5) * 2 * torch.pi / 5
    p = rad * torch.stack((torch.cos(theta), torch.sin(theta)), -1)
    dt = 2 * rad * np.sin(2 * np.pi / 5) / 1.4
    a = NS(
        num_trajs=N,
        points=p.expand(N, 5, 2),
        n_points=5,
        time_to_start=1,
        origin=torch.zeros(3),
        total_time=torch.full((N,), 5 * dt),
        dT=torch.full((N,), dt),
    )
    star = function(nodes(TRAJ + "pointed_star", STAR, "pos"))
    u = torch.rand(N) * 10
    return dict(h=h, knots=b, t=t, poly=poly, u=u, star=star(a, u)[:, :2])


def scorer():
    pos = torch.randn(N, 3)
    vel = torch.randn(N, 3)
    rate = torch.randn(N, 3)
    ref = torch.randn(N, 6)
    action = torch.rand(N, 4) * 2 - 1
    before = torch.rand(N, 4) * 2 - 1
    angle = torch.randn(N)
    tilt = torch.rand(N)
    index = torch.arange(N) % 20
    arrays = dict(
        pos=pos,
        vel=vel,
        rate=rate,
        ref=ref,
        action=action,
        before=before,
        index=index,
        angle=angle,
        tilt=tilt,
    )
    state = NS(up=tilt[:, None, None].expand(-1, 1, 3), vel_b=rate[:, None], pos=pos[:, None])
    zeros = torch.zeros((N, 1))
    obj = NS(
        drone=state,
        rpos=ref[:, None, :3] - state.pos,
        progress_buf=index,
        stats={"tracking_error": zeros.clone(), "tracking_error_ema": zeros.clone()},
        alpha=0.9,
        policy_actions=action[:, None],
        action_error_order1=torch.norm(action - before, dim=-1, keepdim=True),
        reward_distance_scale=5.0,
        reward_spin_weight=1.0,
        reward_up_weight=1.0,
        count=12,
        linear_a=zeros,
        linear_jerk=zeros,
        linear_snap=zeros,
        max_episode_length=1000,
        reset_thres=1.0,
    )
    for name, cap, w in (
        ("action_norm", "norm", 0.0),
        ("action_smoothness", "smoothness", 2.0),
        ("acc", "acc", 0.0),
        ("jerk", "jerk", 0.0),
        ("snap", "snap", 0.0),
    ):
        setattr(obj, "reward_" + name + "_weight_init", w)
        setattr(obj, "reward_" + name + "_weight_lr", 0.0)
        setattr(obj, "reward_" + cap + "_max", w)
    node = nodes(
        "omni_drones/envs/single/track",
        "d0d060975194d4eb409401db500ba7d332722eaeab204e9adf2bba10a6fb6935",
        "_compute_reward_and_done",
    )
    ctx = {"torch": torch, "self": obj}
    statements(node, 475, 508, ctx)
    statements(node, 533, 533, ctx)
    return dict(**arrays, reward=ctx["reward"].flatten(), done=ctx["done"].flatten())


if __name__ == "__main__":
    x = {**scorer(), **paths()}
    np.savez_compressed(Path("outputs/reference.npz"), **{k: np.asarray(t) for k, t in x.items()})
    print(torch.__version__, N, "cases")
