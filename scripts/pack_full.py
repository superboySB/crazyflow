"""Validate complete scenes as they finish. Publish the fixed-order full VLN pack atomically."""

import argparse
import json
from pathlib import Path

import numpy as np

from scale_nav.replay import _publish, write_episode
from scale_nav.short_vln import WINDOW, decode, frame_labels, path_length, windows
from scripts.replay_full import arrivals, full_scenes, sha256


def layout(scenes):
    """Offsets are determined by canonical annotation order, independent of worker timing."""
    rows = {}
    start = 0
    for batch in scenes.values():
        for ep in batch:
            n = len(ep.positions)
            if n < WINDOW or n != len(ep.actions) + 1:
                raise ValueError(f"Invalid demonstration length for {ep.episode_id}")
            rows[ep.episode_id] = {
                "key": ep.episode_id,
                "scene": ep.scene_id,
                "split": ep.split,
                "start": start,
                "frames": n,
                "instruction": ep.instruction,
                "length_m": path_length(ep.actions),
            }
            start += n
    return rows, start


def validate_episode(simulation, ep, scene_digest):
    """Check sidecar settings, digests and physical labels against the official release."""
    folder = simulation / ep.episode_id
    if not (folder / "source.json").is_file():
        raise FileNotFoundError(f"Missing episode sidecar in {folder}")
    index_row = write_episode(ep, None, simulation, scene_digest)
    with np.load(folder / "trajectory.npz", allow_pickle=False) as trajectory:
        np.testing.assert_array_equal(trajectory["position"], ep.positions)
        np.testing.assert_array_equal(trajectory["quat_wxyz"], ep.quats)
        np.testing.assert_array_equal(trajectory["action_delta_body"], ep.actions)
        np.testing.assert_equal(trajectory["fps"], 4)
        np.testing.assert_equal(trajectory["action_dt"], 0.25)
    # Reuse short_vln's exact action check, video decoding and RGB resize.
    images, digest = decode(folder, ep)
    return index_row, images, digest


def write_manifest(folder, rows):
    summary = {}
    for name in ("train", "val"):
        batch = [r for r in rows if r["split"] == name]
        summary[name] = {
            "episodes": len(batch),
            "scenes": len({r["scene"] for r in batch}),
            "frames": sum(r["frames"] for r in batch),
            "windows": len(windows(batch)),
            "instructions": len({r["instruction"] for r in batch}),
        }
    manifest = {
        "max_steps": None,
        "max_metres": None,
        "window": WINDOW,
        "fps": 4,
        "summary": summary,
        "episodes": rows,
    }
    _publish(folder / "manifest.json", json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    return summary


def pack(scenes, output, poll):
    simulation = output / "simulation"
    final = output / "pack"
    if final.exists():
        raise FileExistsError(f"Refusing to replace a published pack at {final}")
    staging = output / "pack.partial"
    staging.mkdir(parents=True, exist_ok=True)
    rows, n = layout(scenes)
    print(f"Packing all {len(rows)} episodes, {n} frames", flush=True)
    rgb = np.lib.format.open_memmap(
        staging / "rgb.npy", dtype=np.uint8, mode="w+", shape=(n, 3, 144, 256)
    )
    index = {}
    files = arrivals(output / "rendered", scenes, ".json", poll)
    for i, (scene, path) in enumerate(files, start=1):
        batch = scenes[scene]
        receipt = json.loads(path.read_text())
        if (
            receipt["scene"] != scene
            or receipt["episodes"] != [e.episode_id for e in batch]
            or receipt["frames"] != sum(len(e.positions) for e in batch)
        ):
            raise ValueError(f"Inconsistent scene receipt for {scene}")
        for ep in batch:
            key = ep.episode_id
            row = rows[key]
            index[key], images, row["video_sha256"] = validate_episode(
                simulation, ep, receipt["sha256"]
            )
            start = row["start"]
            rgb[start : start + row["frames"]] = images
        print(f"{scene} {i}/{len(scenes)} scenes, {len(index)} episodes verified", flush=True)
    rgb.flush()
    del rgb
    if index.keys() != rows.keys():
        raise ValueError("Replay coverage differs from the release")
    episodes = [ep for batch in scenes.values() for ep in batch]
    labels = [frame_labels(ep.actions) for ep in episodes]
    prev, action, stop = [np.concatenate(a) for a in zip(*labels, strict=True)]
    np.savez(staging / "labels.npz", prev=prev, action=action, stop=stop)
    summary = write_manifest(staging, list(rows.values()))
    for name in summary:
        ids = [key for key, row in rows.items() if row["split"] == name]
        _publish(simulation / f"{name}.txt", "".join(k + "\n" for k in ids))
    _publish(simulation / "awm_meta.jsonl", "".join(json.dumps(index[k]) + "\n" for k in rows))
    paths = [simulation / name for name in ("awm_meta.jsonl", "train.txt", "val.txt")]
    paths.extend(staging / name for name in ("rgb.npy", "labels.npz", "manifest.json"))
    hashes = {p.name: sha256(p) for p in paths}
    _publish(staging / "checksums.json", json.dumps(hashes, indent=2) + "\n")
    staging.rename(final)
    print(json.dumps({"summary": summary, "sha256": hashes}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="ScaleNav checkout")
    parser.add_argument("--output", type=Path, required=True, help="Full data root")
    parser.add_argument(
        "--poll", type=float, default=0, help="Seconds between checks, 0 fails fast"
    )
    args = parser.parse_args()
    pack(full_scenes(args.source), args.output, args.poll)


if __name__ == "__main__":
    main()
