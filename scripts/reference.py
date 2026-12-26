"""Generate the optional PyTorch comparison set. Never imported during training."""

import ast
import hashlib
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch

SOURCE = "https://raw.githubusercontent.com/thu-uav/HCSP/009961b8f5702dd0c1c943cef0e01e09dfcd138d/"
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


def main():
    reference = functions(
        "hcsp/utils/volleyball/common.py",
        "dbe34ce01be561a58bf73ed04c51cd7f00a556ef20ae5e15d144c1c986f59a73",
        [
            "calculate_drone_pass_the_net",
            "calculate_ball_in_side",
            "calculate_ball_hit_the_net",
            "determine_game_result_3v3",
        ],
    )
    result = compile_functions(reference)["determine_game_result_3v3"]
    # In the saved set, group players by team and order by first pass, set, attack.
    pos = RNG.uniform([0.3, -3.0, 0.31], [6.0, 3.0, 3.5], (N, 6, 3)).astype("f")
    pos[:, 3:, 0] *= -1
    idx = np.arange(N)
    pos[idx[::9], idx[::9] % 6, 2] = 0.29
    pos[idx[::7], idx[::7] % 6, 0] = 0.0
    pos[::17, 4, 0] = -0.2
    pos[::19, 0, 2] = 0.3
    ball = RNG.uniform([-7.0, -4.0, 0.0], [7.0, 4.0, 5.0], (N, 3)).astype("f")
    ball[::3, 2] = 0.1
    ball[1::5, 0] = 0.15
    ball[2::31] = [6.0, 2.0, 0.1]
    ball[4::29] = [0.0, 2.0, 2.43]
    racket = RNG.random((N, 6)) < 0.022
    turn = RNG.random((N, 6)) < 0.024
    last = RNG.random(N) < 0.5
    roles = {
        "FirstPass": 2,
        "SecPass": 3,
        "Att": 4,
        "Opp_FirstPass": 5,
        "Opp_SecPass": 0,
        "Opp_Att": 1,
    }
    order = np.argsort(list(roles.values()))
    win = result(
        *(torch.tensor(x[:, order]) for x in (pos, racket, turn)),
        torch.tensor(ball[:, None]),
        6.0,
        12.0,
        2.43,
        roles,
        torch.tensor(last),
        0.3,
    )
    save(pos=pos, racket=racket, turn=turn, ball=ball, last=last, win=torch.cat(win, dim=1))


if __name__ == "__main__":
    main()
