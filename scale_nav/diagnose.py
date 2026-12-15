"""Measure tracking and expert-endpoint error on demonstration scenes.

These scenes have no evaluation target contracts. Never interpret endpoint
distance or a scripted end of playback as a semantic success rate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import media
from .data import load_episodes
from .evaluate import Teacher
from .geometry import habitat_poses
from .navmesh import NavMesh
from .rollout import Start, rollout, xz
from .teacher import Decision, episode_seed
from .video import Video


class Expert:
    """Replay known demonstration commands, without reading state or correcting errors."""

    def __init__(self, actions):
        self.actions = actions

    def reset(self, instruction, seed):
        self.index = 0

    def act(self, rgb, previous):
        self.index += 1
        return Decision(self.actions[self.index - 1], False, self.index == len(self.actions))


def run_episode(ep, policy, mesh, camera, flight, folder, max_steps):
    reference = habitat_poses(ep.body_positions, ep.quats)
    goal = xz(reference[-1])
    start = Start(
        ep.body_positions[0],
        ep.quats[0],
        ep.forward_offset,
        ep.hfov,
        ep.instruction,
        legacy=ep.episode_id.startswith("legacy_rerender/"),
    )
    with media.writer(folder / (ep.episode_id.replace("/", "__") + ".mp4")) as writer:
        row = rollout(
            start,
            policy,
            camera,
            mesh,
            flight,
            episode_seed(ep.scene_id, ep.episode_id),
            max_steps,
            Video(writer, mesh, goal, ep.instruction),
        )
    if isinstance(policy, Expert) and row["termination"] == "model_stop_after_action":
        row["termination"] = "end_of_demo"
    actual = np.array(row["poses"])
    distances = np.linalg.norm(xz(actual) - goal, axis=1)
    row.update(
        episode=ep.episode_id,
        scene=ep.scene_id,
        split=ep.split,
        endpoint_m=float(distances[-1]),
        closest_m=float(distances.min()),
        initial_distance_m=float(distances[0]),
    )
    if isinstance(policy, Expert):
        row["max_tracking_m"] = float(
            np.linalg.norm(xz(actual) - xz(reference[: len(actual)]), axis=1).max()
        )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "data", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--mode", choices=["kinematic", "dynamics"], required=True)
    parser.add_argument("--policy", choices=["teacher", "expert"], required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8620")
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    episodes = [e for e in load_episodes(args.source) if e.scene_id == args.scene][: args.limit]
    if not episodes:
        parser.error("No demonstrations here")
    from .render import Camera

    camera = Camera(args.data / "scenes" / f"{args.scene}.gs.ply")
    mesh = NavMesh(args.data / "navmeshes" / f"{args.scene}.navmesh")
    flight = None
    if args.mode == "dynamics":
        from .flight import Flight

        flight = Flight()
    teacher = Teacher(args.url) if args.policy == "teacher" else None
    args.output.mkdir(exist_ok=True, parents=True)
    rows = []
    with (args.output / "episodes.jsonl").open("w") as log:
        for ep in episodes:
            row = run_episode(
                ep, teacher or Expert(ep.actions), mesh, camera, flight, args.output, args.max_steps
            )
            row["policy"] = args.policy
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            rows.append(row)
            print(ep.episode_id, row["termination"], row["steps"], row["endpoint_m"], flush=True)
    summary = summary_metrics(rows)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


def summary_metrics(rows):
    return {
        "episodes": len(rows),
        "policy": rows[0]["policy"],
        "mode": rows[0]["mode"],
        "mean_endpoint_m": float(np.mean([r["endpoint_m"] for r in rows])),
        "mean_closest_m": float(np.mean([r["closest_m"] for r in rows])),
        "collisions": sum(r["termination"] == "collision" for r in rows),
        "model_stops": sum(r["termination"].startswith("model_") for r in rows),
    }


if __name__ == "__main__":
    main()
