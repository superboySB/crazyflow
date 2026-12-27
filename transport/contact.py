"""Inspect one documented near miss using full obstacles and sampled LiDAR points."""

import json

import jax
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon

from . import guard
from . import runtime as rt
from .figures import BLUE, DARK, GRAY, ORANGE, STYLE, TEAL, save

EPISODE = 207


def replay():
    """Match the batch shape of the second test split for episode 207."""
    env = rt.environment()
    algo = rt.controller(env)
    slots = env.num_agents
    rays = env.top_k_rays
    act = guard.policy(algo, algo.params["policy"], None)

    def trace(key):
        path = rt.test_rollout(env, act, algo.init_rnn_state, key)
        state = path.graph.env_states
        hits = path.graph.states[:, slots : slots * (1 + rays), :2]
        return dict(
            agents=state.agent,
            payload=state.object[:, 0],
            costs=path.costs,
            sensor=hits.reshape(-1, slots, rays, 2),
            num=state.real_num_agents[0],
            centers=state.obstacle.center[0],
            radii=state.obstacle.radius[0],
        )

    def batch(keys):
        return jax.tree.map(lambda x: x[EPISODE % 100], jax.vmap(trace)(keys))

    start = EPISODE // 100 * 100
    keys = rt.keys(guard.TEST, 1000)[start : start + 100]
    return jax.device_get(jax.jit(batch)(keys)), env


def inspect(data, env, output):
    """Resolve an exterior circle-center contact in the local payload edge frame."""
    num = int(data["num"])
    payload = data["payload"]
    phi = payload[:, 4, None] + np.arange(num) * 2 * np.pi / num
    length = env.polygon_length
    v = payload[:, None, :2] + length / (2 * np.sin(np.pi / num)) * np.stack(
        (np.cos(phi), np.sin(phi)), axis=-1
    )
    tangent = (np.roll(v, -1, axis=1) - v) / length
    c = data["centers"][data["radii"] > 0]
    r = data["radii"][data["radii"] > 0]
    offsets = c - v[:, :, None]
    cross = (
        tangent[:, :, None, 0] * offsets[..., 1]
        - tangent[:, :, None, 1] * offsets[..., 0]
    )
    if (cross >= 0).all(axis=1).any():
        raise ValueError(
            "This illustration assumes all obstacle centers are outside the load"
        )
    proj = np.clip((offsets * tangent[:, :, None]).sum(-1), 0, length)
    contact = v[:, :, None] + proj[..., None] * tangent[:, :, None]
    gap = np.linalg.norm(c - contact, axis=-1) - r
    time, index, obs = np.unravel_index(gap.argmin(), gap.shape)
    agents = data["agents"][time, :num, :2]
    hits = data["sensor"][time, :num]
    distance = np.linalg.norm(hits - agents[:, None], axis=-1)
    hits = hits[(distance > 0.001) & (distance < env.params["lidar_radius"] - 0.1)]
    offsets = hits - v[time, :, None]
    proj = np.clip((offsets * tangent[time, :, None]).sum(-1), 0, length)
    points = v[time, :, None] + proj[..., None] * tangent[time, :, None]
    sampled = float(np.linalg.norm(hits - points, axis=-1).min() * 1000)
    origin = contact[time, index, obs]
    tx, ty = tangent[time, index]
    rotation = np.array([[tx, -ty], [ty, tx]])

    def project(x):
        return (x - origin) @ rotation * 1000

    axis = (("View from the payload", 350), ("Contact point", 3.5))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0), layout="constrained")
        for ax, (title, lim) in zip(axes[:2], axis, strict=True):
            for center, radius in zip(project(c), r, strict=True):
                ax.add_patch(
                    Circle(
                        center,
                        1000 * radius,
                        facecolor="#fae3db",
                        edgecolor=ORANGE,
                        lw=1.3,
                    )
                )
            ax.add_patch(
                Polygon(
                    project(v[time]),
                    closed=True,
                    facecolor="#ccece7",
                    edgecolor=TEAL,
                    lw=1.4,
                )
            )
            ax.scatter(
                *project(hits).T,
                s=30,
                facecolor=BLUE,
                edgecolor="white",
                lw=0.65,
                zorder=4,
            )
            ax.set(
                title=title,
                xlim=(-lim, lim),
                ylim=(-lim, lim),
                aspect="equal",
                xlabel="Along edge (mm)",
                ylabel="Inward (mm)",
            )
            ax.grid()
        for agent in project(agents):
            axes[0].add_patch(
                Circle(
                    agent,
                    1000 * env.agent_radius,
                    fill=False,
                    ls="--",
                    edgecolor=GRAY,
                    lw=1,
                )
            )
        axes[0].scatter(0, 0, s=260, facecolor="none", edgecolor=DARK, lw=1.2)
        axes[1].text(-3.2, 1.1, "Payload", color=TEAL, weight="bold")
        axes[1].text(1.2, -2.8, "Obstacle", color=ORANGE, weight="bold")
        axes[1].text(-3.2, -1.1, "LiDAR hit", color=BLUE, weight="bold")
        axes[1].scatter(0, 0, s=34, facecolor=DARK, edgecolor="white", lw=0.7, zorder=3)
        ax = axes[2]
        choice = np.arange(time - 4, time + 5)
        values = gap.min((1, 2))[choice] * 1000
        ax.plot(choice, values, marker="o", color=TEAL)
        ax.scatter(time, values[4], s=70, color=ORANGE, zorder=5)
        ax.axhline(0, color=GRAY, ls="--", lw=0.9)
        ax.set(
            title="Minimum payload clearance",
            xticks=choice,
            xlabel="Simulation step",
            ylabel="Full-circle gap (mm)",
            ylim=(-5, 75),
        )
        ax.set_box_aspect(1)
        ax.grid()
        ax.annotate(
            f"{values[4]:+.3f} mm",
            xy=(time, values[4] + 1.6),
            xytext=(time, 24),
            ha="center",
            color=ORANGE,
            weight="bold",
            arrowprops=dict(arrowstyle="->", color=ORANGE),
        )
        save(fig, output / "contact.png")
    return dict(
        episode=EPISODE,
        test_seed=guard.TEST,
        step=int(time),
        payload_gap_mm=float(gap.min() * 1000),
        lidar_gap_mm=sampled,
        max_cost=float(data["costs"].max()),
        active_hits=len(hits),
    )


def contact(args):
    args.output.mkdir(parents=True, exist_ok=True)
    info = inspect(*replay(), args.output)
    print(info)
    (args.output / "contact.json").write_text(json.dumps(info, indent=2) + "\n")
