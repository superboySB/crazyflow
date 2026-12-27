"""Evaluate the upstream Torch formulas with fixed mock sensor arrays. Optional Docker only."""

import ast
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace as NS
from urllib.request import urlopen

import numpy as np
import torch

REPO = "https://raw.githubusercontent.com/thu-uav/multi-UAV-formation/c4f1a6b73cde79ddbad96d7956475d3fb929c3ba/"
N = 512


def read(path, sha):
    """Load pinned upstream source and verify its expected file digest."""
    if root := os.getenv("THU_SOURCE"):
        data = (Path(root) / path).read_bytes()
    else:
        with urlopen(REPO + path, timeout=60) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(path)
    return data.decode()


def load():
    """Isolate the original numeric expressions from the simulator integration."""
    cfg = read(
        "cfg/task/FormationUnified.yaml",
        "89fffe9aa0eee80bfd448dfafdbd858a7233d7305d533acbc954a0988447e179",
    )
    values = {}
    for line in cfg.splitlines():
        k, _, v = line.partition("#")[0].partition(":")
        v = v.strip()
        if k and k.isidentifier() and v:
            try:
                values[k] = ast.literal_eval(v.title())
            except ValueError:
                continue
    src = read(
        "omni_drones/envs/formation_unified.py",
        "42084f35a7303c234ad4ea8efe9389c5e0afa24e07a405ef1389004985f8e86d",
    )
    tree = ast.parse(src)
    functions = {f.name: f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef)}
    fn = functions["_compute_reward_and_done"]
    # Remove TensorDict writes and stop immediately after the reward tensor is computed.
    body = []
    for node in fn.body:
        if ast.unparse(node).startswith("self.stats["):
            if ast.unparse(node).startswith("self.stats['reward']"):
                break
            continue
        body.append(node)
    fn.body = (
        body
        + ast.parse(
            "return cost_l,cost_l_unnormalized,morl_formation,morl_obstacle,"
            "morl_forward,morl_smooth,reward,success,truncated,done,hit_c,hit_b,crash,too_close"
        ).body
    )
    grid = functions["set_cube_pos_grid"]
    grid.body += ast.parse("return idx").body
    module = ast.Module(
        body=[
            functions["laplacian"],
            functions["cost_formation_laplacian"],
            grid,
            functions["throw_multi_ball"],
            fn,
        ],
        type_ignores=[],
    )
    context = {"torch": torch, "vmap": torch.vmap}
    exec(compile(ast.fix_missing_locations(module), "<upstream reward>", "exec"), context)
    # Isolate the numeric subexpressions before the simulator-specific TensorDict is built.
    assignments = [a for a in ast.walk(tree) if isinstance(a, ast.Assign)]
    scatter = []
    for prefix in (
        "self.drone_grid = torch.tensor",
        "drone_grids = pos",
        "rel_pos = self.cubes_pos",
        "distance = torch.norm(rel_pos",
        "obs_static = torch.min(distance",
    ):
        (statement,) = [a for a in assignments if ast.unparse(a).startswith(prefix)]
        scatter.append(statement)
    stencil = compile(ast.Module(body=scatter, type_ignores=[]), "<upstream stencil>", "exec")
    return context, stencil, NS(**values)


def capture_geometry(context, stencil, x, arrays):
    """Probe original launch, grid and range calculations with mock state."""
    x.cfg.task.eval = False
    x.cfg.sim = NS(dt=0.02)
    x.dt = 0.02
    x.border = x.cfg.task.grid_border
    x.margin = x.cfg.task.static_margin
    x.grid_size = x.cfg.task.grid_size
    x.envs_positions = torch.zeros((N, 3))
    arrays["grid_indices"] = context["set_cube_pos_grid"](x)
    arrays["grid_pos"] = x.cubes_pos[..., :2]
    state = dict(self=x, torch=torch, pos=arrays["pos"])
    x.cubes_pos = torch.nn.functional.pad(arrays["columns"], (0, 1))
    exec(stencil, state)
    arrays["ranges"] = state["obs_static"]

    # Execute the complete flight-pattern-1 launch, retaining its random inputs.
    class Probe:
        def __init__(self):
            self.draws = []

        def __getattr__(self, key):
            return getattr(torch, key)

        def rand(self, *args, **kwargs):
            value = torch.rand(*args, **kwargs)
            self.draws.append(value.clone())
            return value

    probe = Probe()
    context["torch"] = probe
    x.drone.pos = arrays["pos"]
    x.random_ball_speed = True
    x.flag = torch.zeros((N, 2), dtype=bool)
    x.t_throw = torch.full((N, 2), 150.0)
    x.t_launched = torch.zeros((N, 2))
    x.t_hit = torch.zeros((N, 2))
    x.ball_reward_flag = torch.zeros_like(x.flag)
    x.progress_buf = x.progress_buf.float()

    def remember(name, data, indices):
        torch.testing.assert_close(indices, torch.arange(N * 2))
        arrays[name] = data[..., :3].reshape(N, 2, 3)

    x.ball.set_world_poses = lambda positions, env_indices: remember(
        "launch_pos", positions, env_indices
    )
    x.ball.set_velocities = lambda values, env_indices: remember("launch_vel", values, env_indices)
    context["throw_multi_ball"](x)
    speed, direction, duration, height, xpick, ypick = probe.draws
    arrays["draw_speed"] = speed
    arrays["draw_direction"] = direction.reshape(N, 2, 2)
    arrays["draw_duration"] = duration.reshape(N, 2)
    arrays["draw_height"] = height.reshape(N, 2)
    arrays["draw_picks"] = torch.stack((xpick, ypick), dim=-1).reshape(N, 2, 2)


def generate():
    """Write deterministic Torch inputs and outputs for offline differential tests."""
    torch.set_num_threads(1)
    torch.manual_seed(140395)
    context, stencil, task = load()
    lap = context["laplacian"]
    formula = context["_compute_reward_and_done"]
    x = NS(
        cfg=NS(task=task),
        num_envs=N,
        device="cpu",
        ball_num=2,
        static_obs_num=10,
        real_flight=0,
        track_pos=False,
        drone=NS(n=3),
        alpha=0.0,
        max_episode_length=900,
    )
    for attr in (
        "safe_distance",
        "formation_coeff",
        "height_coeff",
        "velocity_coeff",
        "obs_safe_distance",
        "soft_obs_safe_distance",
        "ball_hit_distance",
        "col_hit_distance",
        "reward_effort_weight",
        "morl_smooth_coeff",
        "morl_forward_coeff",
        "morl_formation_coeff",
        "morl_obstacle_coeff",
    ):
        setattr(x, attr, getattr(task, attr))
    x.ball_hard_coeff = task.ball_hard_reward_coeff / task.ball_reward_coeff
    target = torch.tensor([[1.0, 0.0, 1.5], [-0.5, 0.866, 1.5], [-0.5, -0.866, 1.5]])
    x.target_height = 1.5
    x.target_vel = torch.tensor([0.0, 2.0, 0.0])
    x.final_pos = target + torch.tensor([0.0, 32.4, 0.0])
    x.formation_L = lap(target, True)
    x.formation_L_unnormalized = lap(target, False)
    x.standard_formation_size = torch.cdist(target, target).max()
    pos = target + (torch.rand(N, 3, 3) - 0.5) * 0.7
    pos[..., 1] += torch.rand(N, 1) * 8 + 37
    pos[0::11, 0, 2] = 0.1
    pos[1::11, 1, 2] = 3.0
    pos[2::11, 2] = pos[2::11, 1] + 0.03
    vel = torch.randn(N, 3, 3) + x.target_vel
    head = torch.randn(N, 3, 3) * 0.35 + torch.tensor([1.0, 0.0, 0.0])
    x.rheading = torch.tensor([1.0, 0.0, 0.0]) - head
    yaw = torch.randn(N, 3)
    x.root_states = torch.cat((pos, torch.ones(N, 3, 4), vel), -1)
    x.drone.vel = torch.cat((vel, yaw[..., None]), -1)
    x.drone.get_world_poses = lambda: (pos, None)
    x.get_env_poses = lambda value: value
    x.drone.throttle_difference = torch.rand(N, 3) * 0.01
    x.effort = torch.rand(N, 3) * 3
    x.current_network = torch.randn(N, 3, 3)
    x.last_network = torch.zeros_like(x.current_network)
    x.drone_pdist = torch.cdist(pos, pos)[:, ~torch.eye(3, dtype=bool)].reshape(N, 3, 2, 1)
    columns = pos[:, :1, :2] + torch.randn(N, 10, 2)
    columns[::5, 0] = pos[::5, 0, :2] + 0.025
    x.relative_c_dis = torch.cdist(pos[..., :2], columns)
    ball = pos[:, :2] + torch.randn(N, 2, 3)
    ball[::7, 1] = pos[::7, 2] + 0.03
    velocity = torch.randn(N, 2, 3)
    x.ball = NS(
        get_linear_velocities=lambda: velocity, get_world_poses=lambda: (ball, torch.zeros(N, 2, 4))
    )
    x.relative_b_dis = torch.cdist(pos, ball)
    x.ball_reward_flag = torch.rand(N, 2) > 0.3
    x.ball_alarm = torch.ones_like(x.ball_reward_flag)
    x.t_launched = torch.where(x.ball_reward_flag, 35.0, float("nan"))
    x.progress_buf = torch.where(torch.arange(N) % 2 == 0, 900, 317)
    x.bad_terminate = torch.zeros((N, 3), dtype=torch.bool)
    arrays = dict(
        pos=pos,
        vel=vel,
        head=head,
        yaw=yaw,
        throttle=x.drone.throttle_difference,
        effort=x.effort,
        action=x.current_network.norm(dim=-1),
        columns=columns,
        ball=ball,
        velocity=velocity,
        launched=x.ball_reward_flag,
        progress=x.progress_buf,
    )
    for evaluation in [False, True]:
        task.eval = evaluation
        if evaluation:
            x.bad_terminate[::9] = True
        arrays[f"previous_{evaluation}"] = x.bad_terminate.any(-1)
        norm, raw, a, b, c, d, rew, success, safe, done, col, projectile, crash, close = formula(x)
        arrays["norm"] = norm[:, 0]
        arrays["raw"] = raw[:, 0]
        arrays[f"terms_{evaluation}"] = torch.stack([a.expand_as(b), b, c, d], -1)
        arrays[f"reward_{evaluation}"] = rew
        arrays[f"success_{evaluation}"] = success[:, 0].bool()
        arrays[f"intact_{evaluation}"] = safe[:, 0].bool()
        arrays[f"done_{evaluation}"] = done
        arrays["flags"] = torch.stack(
            [col.any(1), projectile.any(1), close[:, 0], crash.any(1)], -1
        )
    capture_geometry(context, stencil, x, arrays)
    np.savez_compressed("outputs/reference.npz", **{k: v.numpy() for k, v in arrays.items()})
    print(f"PyTorch {torch.__version__}, {N} snapshots in both train and eval modes")


if __name__ == "__main__":
    generate()
