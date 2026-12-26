"""Generate the optional PyTorch comparison set. Never imported during training."""

import ast
import hashlib
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from urllib.request import urlopen

import numpy as np
import torch

SOURCE = "https://raw.githubusercontent.com/thu-uav/Multi-UAV-pursuit-evasion/c1041e822e3e0fafbaad687de4e5093db0742e0b/"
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


def extract():
    vector = functions(
        "omni_drones/utils/torch.py",
        "0b0845d1d0b95ec6fc38f944d9325b9fff40e973644684a14a395419775dd2c7",
        ["cpos", "off_diag"],
    )
    foot, sight, policy, step, score = functions(
        "omni_drones/envs/hide_and_seek/hideandseek.py",
        "b3075cb3bef25b57b0eb023413a18bfb3fec6b82956839ca8eccc87e93e59372",
        [
            "is_perpendicular_line_intersecting_segment",
            "is_line_blocked_by_cylinder",
            "_get_dummy_policy_prey",
            "_pre_sim_step",
            "_compute_reward_and_done",
        ],
    )
    # Keep the original velocity assignment and the original scoring math up to reward.
    velocity = next(
        node
        for node in step.body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Subscript)
        and ast.unparse(node.targets[0]).startswith("target_vel[")
    )
    step.args = ast.parse("def velocity(self, forces_target, target_vel): pass").body[0].args
    step.body = [velocity, *ast.parse("return target_vel").body]
    idx = next(
        i
        for i, node in enumerate(score.body)
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "reward"
    )
    score.body = (
        score.body[: idx + 1]
        + ast.parse("return capture_flag, collision_flag, reward.mean(1)").body
    )
    return compile_functions([*vector, foot, sight, policy, step, score])


def main():
    funcs = extract()

    def random(shape, low, high):
        return torch.tensor(RNG.uniform(low, high, shape), dtype=torch.float32)

    pos = random((N, 3, 3), [-0.79, -0.79, 0.03], [0.79, 0.79, 1.25])
    vel = random((N, 3, 3), -0.75, 0.75)
    prey = random((N, 1, 3), [-0.73, -0.73, -0.03], [0.73, 0.73, 1.22])
    cyl = random((N, 6, 3), -0.65, 0.65)
    cyl[..., 2] = 0.6
    cyl[::2, 4:] = torch.tensor([20.0, 0.0, -1.0])
    # Unobstructed near contacts and short-range sightings denied by a pillar.
    pos[::8, :1] = prey[::8] + torch.tensor([0.25, 0.0, 0.0])
    cyl[::16, :1, :2] = prey[::16, :, :2] + torch.tensor([0.125, 0.0])

    def body(x):
        return SimpleNamespace(
            get_world_poses=lambda *args: (x, None),
            get_velocities=lambda: vel,
            throttle_difference=torch.zeros(N, 3),
        )

    relative = torch.vmap(funcs["cpos"])
    rc = relative(pos, cyl)
    k = torch.argsort(torch.norm(rc, dim=-1), dim=-1)[..., :3]
    mask = cyl[..., 2] < 0
    hidden = funcs["is_line_blocked_by_cylinder"](pos, prey, cyl, 0.1)
    env = SimpleNamespace(
        device="cpu",
        num_envs=N,
        num_agents=3,
        get_env_poses=lambda x: x,
        drone=body(pos),
        target=body(prey),
        cylinders=body(cyl),
        cylinders_mask=mask,
        stats=defaultdict(lambda: torch.zeros(N, 1)),
        arena_size=0.9,
        max_height=1.2,
        target_detect_radius=100.0,
        cylinder_size=0.1,
        v_prey=1.3,
        catch_radius=0.3,
        collision_radius=0.07,
        dist_reward_coef=1.0,
        catch_reward_coef=60.0,
        detect_reward_coef=0.0,
        speed_coef=10.0,
        collision_coef=100.0,
        smoothness_coef=0.0,
        action_error_order1=torch.zeros(N, 3),
        cfg=SimpleNamespace(task=SimpleNamespace(v_drone=1.0)),
        progress_buf=torch.full((N,), 10),
        max_episode_length=800,
        blocked=hidden,
        broadcast_detect=(~hidden).any(-1, keepdim=True),
        drone_rpos=torch.vmap(funcs["off_diag"])(relative(pos, pos)),
        k_nearest_cylinders=rc.gather(2, k[..., None].expand(-1, -1, -1, 3)),
        k_nearest_cylinders_mask=mask[:, None].expand(-1, 3, -1).gather(2, k),
    )
    force = funcs["_get_dummy_policy_prey"](env)
    speed = funcs["_pre_sim_step"](env, force, torch.zeros_like(force))
    capture, collision, reward = funcs["_compute_reward_and_done"](env)
    save(
        pos=pos,
        vel=vel,
        prey=prey,
        cyl=cyl[..., :2],
        hidden=hidden,
        force=force,
        speed=speed,
        capture=capture,
        collision=collision,
        reward=reward,
    )


if __name__ == "__main__":
    main()
