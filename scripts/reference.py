"""Optional, isolated CPU reference for VolleyBots reward/termination and 1v1 rulings."""

import ast
import hashlib
from pathlib import Path
from types import SimpleNamespace
from urllib.request import urlopen

import numpy as np
import torch

COMMIT = "10e3701e480b518041c8be6a40efee7bdcb69283"
BASE = f"https://raw.githubusercontent.com/thu-uav/VolleyBots/{COMMIT}/volley_bots/envs/"
N = 1024
RNG = np.random.default_rng(481615)


def module(path, digest, names):
    """Extract only pinned upstream functions. The Isaac state is supplied by fixtures."""
    with urlopen(BASE + path, timeout=60) as response:
        raw = response.read()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Source digest changed")
    functions = {f.name: f for f in ast.walk(ast.parse(raw)) if isinstance(f, ast.FunctionDef)}
    selected = [functions[key] for key in names]
    if "_compute_reward_and_done" in names:
        node = functions["_compute_reward_and_done"]
        # Stop just before logging. No reward or termination equation is rewritten.
        end = next(
            i
            for i, row in enumerate(node.body)
            if isinstance(row, ast.AnnAssign)
            and isinstance(row.target, ast.Name)
            and row.target.id == "done"
        )
        node.body = (
            node.body[: end + 1] + ast.parse("return reward.mean(-1), done.squeeze(-1)").body
        )
    namespace = {"torch": torch, "NNF": torch.nn.functional}
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[])),
            "<VolleyBots>",
            "exec",
        ),
        namespace,
    )
    return namespace


def duel():
    functions = module(
        "competitive/utils/rules.py",
        "3409b7c62204503a26329a214041b16afd856d0d4be182270c1edea84b7a733a",
        [
            "in_half_court_0",
            "in_half_court_1",
            "in_half_court",
            "_not_in_bounds",
            "calculate_ball_hit_net",
            "calculate_drone_hit_net",
            "determine_game_result",
        ],
    )
    pos = RNG.uniform([-0.2, -1.6, 0.1], [3.0, 1.6, 3.0], (N, 2, 3)).astype("f")
    pos[:, 1, 0] *= -1
    ball = RNG.uniform([-3.5, -1.75, 0.0], [3.5, 1.75, 5.0], (N, 3)).astype("f")
    ball[::3, 2] = 0.1
    ball[1::5, 0] = 0.15
    ball[2::31] = [3.0, 1.5, 0.1]
    ball[4::29] = [0.0, 1.0, 2.43]
    body = RNG.random((N, 2)) < 0.04
    wrong = RNG.random((N, 2)) < 0.05
    turn = RNG.integers(0, 2, N)
    draw, result, _ = functions["determine_game_result"](
        6.0,
        3.0,
        2.43,
        0.1,
        torch.tensor(ball[:, None]),
        torch.tensor(turn),
        torch.tensor(wrong),
        torch.tensor(body),
        torch.tensor(pos),
        torch.tensor([[1.5, 0.0, 2.0], [-1.5, 0.0, 2.0]]),
    )
    return dict(
        pos=pos, body=body, wrong=wrong, ball=ball, turn=turn, result=result[:, 0], draw=draw[:, 0]
    )


def cooperative(attack):
    names = ["turn_to_mask", "check_out_of_court", "check_hit_net", "_compute_reward_and_done"]
    if attack:
        src = "cooperative/multi_attack_volleyball_easy.py"
        sha = "4df4b05f0fffaa43ce2c7b1aa6456f3b23dd65cc2e2636cc49574f7fbbbfa490"
        names.append("turn_to_reward")
        anchor = [[2.0, -2.5, 2.5], [2.0, 2.5, 3.5]]
    else:
        src = "cooperative/multi_juggle_volleyball.py"
        sha = "862ba30c11335dfc663de8525a13f64d36850776f9ae58cb6351edca3b226457"
        anchor = [[4.5, -2.5, 2.0], [4.5, 2.5, 2.0]]
    funcs = module(src, sha, names)
    pos = RNG.uniform([-0.3, -3.8, 0.0], [8.0, 3.8, 4.0], (N, 2, 3)).astype("f")
    ball = RNG.uniform([-9.5, -4.9, 0.0], [9.5, 4.9, 7.0], (N, 3)).astype("f")
    ball[::3, 2] = 0.1
    ball[1::4, 1] = 0.0
    ball[1::9, 0] = -0.05
    ball[2::13] = [-4.5, 0.0, 0.1]
    vel = RNG.uniform(-6.0, 6.0, size=(N, 3)).astype("f")
    before = ball - vel * 0.02
    turn = RNG.integers(0, 3 if attack else 2, N)
    event = RNG.random(N) < 0.35
    nearest = np.linalg.norm(pos - ball[:, None], axis=-1).argmin(-1)
    touched = event[:, None] & (np.arange(2) == nearest[:, None])
    body = touched & (RNG.random((N, 2)) < 0.12)
    hit = touched & ~body
    env = SimpleNamespace(
        num_envs=N,
        device="cpu",
        min_height=4.0,
        racket_radius=0.2,
        ball_radius=0.1,
        L=18.0,
        W=9.0,
        H_NET=2.43,
        anchor_radius=0.5,
        target_radius=1.0,
        target=torch.tensor([-4.5, 0.0]),
        anchor=torch.tensor(anchor),
        drone=SimpleNamespace(pos=torch.tensor(pos)),
        ball_pos=torch.tensor(ball[:, None]),
        ball_last_pos=torch.tensor(before[:, None]),
        ball_vel=torch.tensor(vel[:, None]),
        ball_last_vel=torch.zeros(N, 1, 3),
        turn=torch.tensor(turn[:, None]),
        rpos_ball=torch.tensor(pos - ball[:, None]),
        contact_sensor=SimpleNamespace(
            data=SimpleNamespace(net_forces_w=torch.tensor(event[:, None, None]))
        ),
        progress_buf=torch.full((N,), 8.0),
        last_hit_step=torch.zeros(N, 2),
        last_cross_step=torch.zeros(N, 1),
        reward_shaping=True,
        ball_before_spike_vel=torch.zeros(N, 3),
        ball_after_spike_vel=torch.zeros(N, 3),
        ball_spike_time=torch.zeros(N, 1),
        max_episode_length=800,
        _should_render=lambda _: False,
        check_ball_near_racket=lambda: torch.tensor(~body),
    )
    env.check_out_of_court = lambda x: funcs["check_out_of_court"](env, x)
    env.check_hit_net = lambda x, r: funcs["check_hit_net"](env, x, r)
    reward, done = funcs["_compute_reward_and_done"](env)
    return dict(
        pos=pos,
        ball=ball,
        vel=vel,
        before=before,
        hit=hit,
        body=body,
        turn=turn,
        reward=reward,
        done=done,
    )


def main():
    groups = dict(duel=duel(), attack=cooperative(True), juggle=cooperative(False))
    path = Path("outputs/reference.npz")
    np.savez_compressed(
        path,
        **{
            f"{task}_{name}": np.asarray(x)
            for task, group in groups.items()
            for name, x in group.items()
        },
    )
    print(f"{N} cases per task, PyTorch {torch.__version__}, {path}")


if __name__ == "__main__":
    main()
