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
SOURCE = "NeuralIMC/28b205d511089fbb402f9b0ee78c8931692195b5"
TRAJ = "torch_control/tasks/trajectory/"
MATH = "torch_control/utils/math_utils"
RADIUS = 2.0
POLY = "7b3163503b21ab3926fd11422380963913eeab34806c1684bff9369f8eee8cb4"
STAR = "b170c5562009876111c54377c7f9bbc599fcf5f60ed49ccc2b71890026450d36"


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
    angle = torch.randn(N).clamp(-3.0, 3.0)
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
    state = NS(pos=pos, vel=vel, quat=torch.stack((angle, angle, angle), 1))
    refs = NS(pos=lambda t: ref[:, :3], vel=lambda t: ref[:, 3:], yaw=lambda t: torch.zeros(N))
    obj = NS(
        num_envs=N,
        ref=refs,
        time=index,
        reward_cfg=NS(smooth=dict(cmd=0.5), min=dict(cmd=0.5), alive=0.0),
        device="cpu",
        distance_threshold=5.0,
    )
    node = nodes(
        "torch_control/tasks/base",
        "0ae3cba40019371837580edaa2f94004e467b04d3a05e323e682bc8356847f14",
        "get_reward",
    )
    scales = torch.tensor([8.0, 8.0, 2.0, 7.0])
    ctx = dict(
        torch=torch,
        self=obj,
        cmd=action * scales,
        last_cmd=before * scales,
        state=state,
        QuadrotorState=NS(full_state=[]),
        ru=NS(quat2euler=lambda q: q),
    )
    statements(node, 318, 347, ctx)
    ctx["base_rewards"] = ctx["rewards"]
    digest = "f2dabddd25249ce1ec2f1e736e68e92802ae4db8a791cf116f53726313ccd1db"
    node = nodes("torch_control/tasks/track", digest, "get_reward")
    statements(node, 155, 172, ctx)
    safe = function(nodes("torch_control/tasks/track", digest, "check_safety_constraints"))
    return dict(**arrays, reward=sum(ctx["base_rewards"].values()), done=~safe(obj, state))


if __name__ == "__main__":
    x = {**scorer(), **paths()}
    np.savez_compressed(Path("outputs/reference.npz"), **{k: np.asarray(t) for k, t in x.items()})
    print(torch.__version__, N, "cases")
