"""Render perturbed body poses and matching waypoint targets using only demonstration scenes."""

import argparse
from itertools import groupby
from pathlib import Path
from time import monotonic

import numpy as np

from scale_nav.data import load_episodes
from scale_nav.geometry import benchmark_camera, habitat_poses, heading, realized, wrap

COUNT = 16
SEED = 231234


def sampling(e, index):
    last = len(e.positions) - 1
    rng = np.random.default_rng([SEED, index])
    frames = np.rint(last * np.array([0, 0.4, 0.75, 0.92])).astype(int)
    draws = np.concatenate(
        [
            frames,
            np.rint(rng.uniform(0.02, 1, 8) * last).astype(int),
            np.maximum(last - rng.integers(0, 10, 4), 0),
        ]
    )
    offsets = rng.uniform([-0.12, -0.18, -0.36], [0.12, 0.18, 0.36], (COUNT, 3))
    offsets[:4] = 0.0
    return draws, offsets


def views(e, index):
    poses = habitat_poses(e.body_positions, e.quats)
    draws, offsets = sampling(e, index)
    for j, (forward, side, angle) in zip(draws, offsets, strict=True):
        pose = poses[j].copy()
        pose[:2] += heading(pose[3]) @ np.array([forward, side])
        pose[3] = wrap(pose[3] - angle)
        yaw = wrap(poses[0, 3] - pose[3])
        yield pose, np.r_[realized(pose, poses[-1])[:2], yaw]


def render(args):
    import jax

    from scale_nav.render import Camera

    episodes = load_episodes(args.source)
    start = monotonic()
    groups = [
        (s, list(rows)) for s, rows in groupby(enumerate(episodes), key=lambda p: p[1].scene_id)
    ]
    if len(groups) != 650 or not 0 <= args.shard < args.shards:
        raise ValueError("Invalid split or shard")
    args.output.mkdir(exist_ok=True, parents=True)
    for i, (scene, group) in enumerate(groups[args.shard :: args.shards]):
        path = args.output / f"{scene}.npz"
        if path.exists():
            continue
        camera = Camera(args.scenes / f"{scene}.gs.ply")
        images, targets = [], []
        for index, episode in group:
            for pose, y in views(episode, index):
                center, rotation = benchmark_camera(pose, 1.066, 0.35)
                images.append(camera.rgb(center, rotation, 69.5))
                targets.append(y)
        ids = np.array([index for index, _ in group])
        with path.with_suffix(".part").open("wb") as f:
            np.savez(
                f, rgb=np.stack(images), targets=np.array(targets, np.float32), ids=ids, seed=SEED
            )
        path.with_suffix(".part").replace(path)
        print(i, scene, ids[0], round(monotonic() - start, 2), flush=True)
        if i % 24 == 23:
            jax.clear_caches()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("/nav/refs/ScaleNav"))
    p.add_argument("--scenes", type=Path, default=Path("/nav/data/interior/scenes"))
    p.add_argument("--output", type=Path, default=Path("/nav/runs/dec20/poses/rgb"))
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    render(p.parse_args())
