"""Generate the optional PyTorch comparison set. Never imported during training."""

import ast
import hashlib
from pathlib import Path
from types import SimpleNamespace
from urllib.request import urlopen

import numpy as np
import torch

SOURCE = "https://raw.githubusercontent.com/thu-uav/JuggleRL_train/7ff6efb499e53b16dbaa024f2397f1101c7614ad/"
N = 1024
RNG = np.random.default_rng(20261227)


def functions(path, digest, names):
    """Only load selected definitions from a verified, pinned upstream source."""
    with urlopen(SOURCE + path, timeout=60) as response:
        raw = response.read()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected source: {path}")
    nodes = {f.name: f for f in ast.walk(ast.parse(raw)) if isinstance(f, ast.FunctionDef)}
    return [nodes[name] for name in names]


def compile_functions(nodes):
    namespace = {"torch": torch, "vmap": torch.vmap}
    code = ast.Module(body=nodes, type_ignores=[])
    exec(compile(ast.fix_missing_locations(code), "<verified upstream>", "exec"), namespace)
    return namespace


def save(**arrays):
    out = Path("outputs/reference.npz")
    np.savez_compressed(out, **{name: np.asarray(x) for name, x in arrays.items()})
    print(f"{N} cases, PyTorch {torch.__version__}, {out}")


def extract_scorer():
    rotate, near, hit, score = functions(
        "omni_drones/envs/pinball/single_juggle.py",
        "71e4f49cfb8c3f0adb5dd185582a77d7c4c3676e81302a4454ebd2a1b78cdb89",
        ["quat_rotate", "check_ball_near_racket", "check_hit", "_compute_reward_and_done"],
    )
    # Keep the original tensor operations up to termination. Drop statistics / TensorDict code.
    idx = next(
        i
        for i, node in enumerate(score.body)
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "terminated"
    )
    score.body = (
        score.body[: idx + 1]
        + ast.parse("return hit, true_hit, reward_new_high > 0, wrong_hit, reward, terminated").body
    )
    return compile_functions([rotate, near, hit, score])


def main():
    funcs = extract_scorer()
    # Two independent adjacent states exercise discrete conditions on both sides of a hit.
    pos = torch.tensor(
        RNG.uniform([-0.2, -0.2, 0.8], [0.2, 0.2, 1.2], (N, 1, 3)), dtype=torch.float32
    )
    pos[::23, :, 2] = 0.29
    pos[1::23, :, 2] = 3.51
    q = torch.tensor(RNG.normal(size=(N, 1, 4)), dtype=torch.float32)
    q[..., 0] += 10
    q = torch.nn.functional.normalize(q, dim=-1)
    axis = funcs["quat_rotate"](q, torch.tensor([0.0, 0.0, 1.0]))
    ball = (
        pos[None]
        + 0.095 * axis[None]
        + torch.tensor(RNG.uniform(-0.065, 0.065, (2, N, 1, 3)), dtype=torch.float32)
    )
    ball[1, ::9, :, 2] = 1.7
    ball[1, 2::23, :, 0] = 2.01
    ball[1, 3::23, :, 2] = 4.1
    ball[1, 4::23, :, 2] = 0.19
    speed = torch.tensor(RNG.normal(size=ball.shape), dtype=torch.float32)
    speed[1, ::5, :, :] = speed[0, ::5, :, :] - torch.tensor([0.0, 0.0, 0.1962])
    cmd = torch.tensor(RNG.uniform(-1, 1, (2, N, 1, 4)), dtype=torch.float32)
    physical = cmd * torch.tensor([10.0, 10.0, 10.0, 0.4]) + torch.tensor([0.0, 0.0, 0.0, 0.4])
    last = 100 - torch.tensor(RNG.choice([3, 4, 15, 16, 30, 31, 35, 36, 90, 1099], N))
    forward = funcs["quat_rotate"](q, torch.tensor([1.0, 0.0, 0.0]))
    zeros = torch.zeros(N, 1)
    env = SimpleNamespace(
        device="cpu",
        dt=0.02,
        drone_rot=q,
        drone=SimpleNamespace(pos=pos, vel_b=speed[0]),
        racket_radius=0.05,
        ball_radius=0.04,
        ball_pos=ball[0],
        ball_linear_vel=speed[1],
        ball_last_vel=speed[0],
        last_hit_t=last.clone(),
        last_hit_step=last[:, None].clone(),
        progress_buf=torch.full((N,), 100),
        rpos=ball[1] - pos,
        rpos_ball=ball[1] - pos,
        drone_near_ball=torch.zeros_like(zeros).bool(),
        roll=zeros,
        pitch=zeros,
        yaw=torch.atan2(forward[..., 1], forward[..., 0]),
        true_hit_step_gap=35,
        use_spin_reward=False,
        use_attitude_penalty=False,
        use_ball_height_reward=True,
        ball_height_max=zeros.clone(),
        target_ball_height=1.6,
        use_distance_clip=False,
        use_pos_xy_penalty=True,
        pos_xy_penalty_weight=1.0,
        use_velocity_penalty=False,
        use_pos_z_penalty=True,
        pos_z_penalty_weight=0.2,
        use_yaw_penalty=True,
        yaw_penalty_weight=10.0,
        use_center_hit_reward=True,
        center_hit_reward_weight=10.0,
        center_hit_reward_scale=5.0,
        use_hit_distance_penalty=False,
        last_hit_xy=pos[..., :2],
        reward_action_smoothness_weight=2.0,
        action_error_order1=torch.norm(cmd[1] - cmd[0], dim=-1),
    )
    for name in ("check_ball_near_racket", "check_hit"):
        setattr(env, name, funcs[name].__get__(env))
    env.racket_near_ball = env.check_ball_near_racket(0.05, 2.0)
    env.ball_pos = ball[1]
    hit, true, apex, wrong, reward, terminated = funcs["_compute_reward_and_done"](env)
    save(
        pos=pos[:, 0],
        quat=q[:, 0, [1, 2, 3, 0]],
        ball=ball[:, :, 0],
        speed=speed[:, :, 0],
        cmd=physical[:, :, 0],
        last=last,
        reward=reward[:, 0],
        flags=torch.cat([hit, true, apex, wrong, terminated], dim=1),
    )


if __name__ == "__main__":
    main()
