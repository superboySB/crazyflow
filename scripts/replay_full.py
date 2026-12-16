"""Render the complete ScaleNav demonstrations as converted scene files arrive.

Run one renderer per GPU with distinct --shard indices and the same --shards.
Run scripts/pack_full.py once, concurrently or afterwards, for final validation
and publication. Both scripts take paths to the same checkout and output root.
"""

import argparse
import hashlib
import json
from collections import Counter
from itertools import groupby
from pathlib import Path
from time import monotonic, sleep

from scale_nav.data import load_episodes
from scale_nav.replay import _publish, write_episode


def full_scenes(source):
    episodes = load_episodes(source)
    by_scene = {s: list(batch) for s, batch in groupby(episodes, lambda ep: ep.scene_id)}
    if (
        len(by_scene) != 650
        or Counter(ep.split for ep in episodes) != {"train": 2460, "val": 140}
        or sum(len(ep.positions) for ep in episodes) != 103501
        or len({e.episode_id for e in episodes}) != len(episodes)
        or any(len({e.split for e in batch}) != 1 for batch in by_scene.values())
    ):
        raise ValueError("Expected the complete released ScaleNav simulation split")
    return by_scene


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def arrivals(folder, scenes, suffix, poll):
    """Yield each atomically published file once, preserving order among available files."""
    pending = set(scenes)
    while pending:
        available = {p.name.removesuffix(suffix) for p in folder.glob("*" + suffix)}
        ready = sorted(pending & available)
        if not ready:
            if poll <= 0:
                raise FileNotFoundError(
                    f"Missing {len(pending)} files, including {min(pending)}{suffix}"
                )
            sleep(poll)
            continue
        for scene in ready:
            yield scene, folder / (scene + suffix)
            pending.remove(scene)


def render_scene(scene, path, batch, output):
    from scale_nav.render import Camera

    simulation = output / "simulation"
    digest = sha256(path)
    camera = None
    if not all((simulation / e.episode_id / "source.json").is_file() for e in batch):
        camera = Camera(path)
    for ep in batch:
        write_episode(ep, camera, simulation, digest, allow_low_contrast=True)
        evidence = simulation / ep.episode_id / "low_contrast.json"
        if evidence.exists():
            print(f"Low contrast observations recorded in {evidence}", flush=True)
    # A receipt is published only after the last episode in this scene was validated.
    receipt = {
        "scene": scene,
        "sha256": digest,
        "episodes": [ep.episode_id for ep in batch],
        "frames": sum(len(ep.positions) for ep in batch),
    }
    _publish(output / "rendered" / f"{scene}.json", json.dumps(receipt) + "\n")
    return receipt["frames"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="ScaleNav checkout")
    parser.add_argument("--scenes", type=Path, required=True, help="Directory of <scene>.gs.ply")
    parser.add_argument("--output", type=Path, required=True, help="Full data root")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument(
        "--poll", type=float, default=0, help="Seconds between checks, 0 fails fast"
    )
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("Expected 0 <= shard < shards")
    scenes = full_scenes(args.source)
    selected = list(scenes)[args.shard :: args.shards]
    (args.output / "rendered").mkdir(exist_ok=True, parents=True)
    print(f"Shard {args.shard}/{args.shards} rendering {len(selected)} scenes", flush=True)
    frames = episodes = 0
    elapsed = 0.0
    failures = []
    files = arrivals(args.scenes, selected, ".gs.ply", args.poll)
    for i, (scene, path) in enumerate(files, start=1):
        start = monotonic()
        batch = scenes[scene]
        try:
            frames += render_scene(scene, path, batch, args.output)
        except ValueError as exc:
            failures.append(scene)
            print(f"Failed {scene}: {exc}", flush=True)
            continue
        episodes += len(batch)
        elapsed += monotonic() - start
        print(
            f"{scene} {i}/{len(selected)} scenes, {episodes} episodes, {frames} frames, "
            f"{elapsed:.1f}s active, {frames / elapsed:.2f} fps",
            flush=True,
        )
        if i % 20 == 0:
            # Splax compiles a separate program per Gaussian count and focal length.
            import jax

            jax.clear_caches()
    if failures:
        raise SystemExit(f"Failed scenes: {failures}")


if __name__ == "__main__":
    main()
