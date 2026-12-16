"""Rebuild ScaleNav simulation videos using the Crazyflow static 3DGS camera."""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import groupby
from pathlib import Path
from time import perf_counter
from urllib.parse import quote

import numpy as np
from scipy.spatial.transform import Rotation

from . import media
from .data import load_episodes


def _publish(path, text):
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(text)
    temporary.replace(path)


def _digests(folder):
    result = {}
    for name in ("video.mp4", "trajectory.npz", "actions.npy"):
        with (folder / name).open("rb") as f:
            result[name] = hashlib.file_digest(f, "sha256").hexdigest()
    return result


def write_episode(ep, camera, output, scene_hash, *, allow_low_contrast=False):
    """Save all source frames. Optionally log bright or dim flat surfaces for review."""
    folder = output / ep.episode_id
    folder.mkdir(parents=True, exist_ok=True)
    video = folder / "video.mp4"
    sidecar = folder / "source.json"
    n = len(ep.positions)
    source = {
        "key": ep.episode_id,
        "scene": ep.scene_id,
        "split": ep.split,
        "instruction": ep.instruction,
        "fps": ep.fps,
        "action_dt": 0.25,
        "num_frames": n,
        "hfov_deg": ep.hfov,
        "cam_forward_m": ep.forward_offset,
        "pose_offset": ep.pose_offset,
        "action_offset": ep.action_offset,
        "scene_sha256": scene_hash,
        "frame": "habitat_world_y_up",
        "convention": "forward_right_clockwise",
        "renderer": "crazyflow_splax",
        "resolution": [512, 288],
    }
    if sidecar.exists():
        saved = json.loads(sidecar.read_text())
        digests = saved.pop("files_sha256", None)
        if saved != source:
            raise ValueError(f"Different source or settings in {folder}")
        if digests is not None and digests != _digests(folder):
            raise ValueError(f"Corrupt cache in {folder}")
        if digests is None:
            media.check_video(video, n, ep.fps)
            np.testing.assert_array_equal(
                np.load(folder / "actions.npy", allow_pickle=False), ep.actions
            )
            with np.load(folder / "trajectory.npz", allow_pickle=False) as data:
                np.testing.assert_array_equal(data["position"], ep.positions)
                np.testing.assert_array_equal(data["quat_wxyz"], ep.quats)
                np.testing.assert_array_equal(data["action_delta_body"], ep.actions)
            source["files_sha256"] = _digests(folder)
            _publish(sidecar, json.dumps(source, indent=2) + "\n")
    else:
        rotations = Rotation.from_quat(np.roll(ep.quats, -1, axis=-1)).as_matrix()
        tmp = video.with_suffix(".partial.mp4")
        low_contrast = []
        with media.writer(tmp) as writer:
            for i, (pos, rot) in enumerate(zip(ep.camera_positions, rotations, strict=True)):
                rgb = camera.rgb(pos, rot, ep.hfov)
                if rgb.shape != (288, 512, 3) or rgb.dtype != np.uint8:
                    raise ValueError(f"Invalid RGB {ep.episode_id} frame {i}")
                contrast = float(rgb.std())
                if contrast < 1:
                    if not allow_low_contrast or not rgb.any():
                        raise ValueError(f"Invalid RGB {ep.episode_id} frame {i}")
                    low_contrast.append(
                        {
                            "frame": i,
                            "camera_position": pos.tolist(),
                            "min": int(rgb.min()),
                            "max": int(rgb.max()),
                            "mean": float(rgb.mean()),
                            "std": contrast,
                            "rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
                        }
                    )
                writer(rgb)
        if low_contrast:
            _publish(folder / "low_contrast.json", json.dumps(low_contrast, indent=2) + "\n")
        media.check_video(tmp, n, ep.fps)
        tmp.replace(video)
        np.save(folder / "actions.npy", ep.actions, allow_pickle=False)
        np.savez_compressed(
            folder / "trajectory.npz",
            position=ep.positions,
            quat_wxyz=ep.quats,
            action_delta_body=ep.actions,
            fps=np.float32(4),
            action_dt=np.float32(0.25),
        )
        source["files_sha256"] = _digests(folder)
        _publish(sidecar, json.dumps(source, indent=2) + "\n")
    return {
        "key": ep.episode_id,
        "scene": ep.scene_id,
        "episode": quote(ep.episode_id, safe=""),
        "video": f"{ep.episode_id}/video.mp4",
        "actions": f"{ep.episode_id}/actions.npy",
        "canonical": ep.instruction,
        "l3_canonical": ep.instruction,
        "num_frames": n,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="ScaleNav checkout")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--scene", action="append")
    group.add_argument("--available", action="store_true", help="Only scenes already downloaded")
    group.add_argument("--all", action="store_true")
    group.add_argument("--smoke", action="store_true", help="Official four episodes")
    args = parser.parse_args()
    episodes = load_episodes(args.source, subset="smoke" if args.smoke else "full")
    all_scenes = {e.scene_id for e in episodes}
    root = args.data / "scenes"
    selected = set(args.scene or all_scenes)
    if args.available:
        selected = {s for s in all_scenes if (root / f"{s}.gs.ply").is_file()}
    if not selected or selected - all_scenes:
        parser.error(f"Empty or unknown selection: {sorted(selected - all_scenes)}")
    index = args.output / "awm_meta.jsonl"
    if index.is_file():
        old = {json.loads(line)["key"] for line in index.read_text().splitlines()}
        if not old.issubset(e.episode_id for e in episodes if e.scene_id in selected):
            parser.error(
                "Requested subset would shrink an existing index. Use a separate output or --available."
            )
    from .render import Camera

    rows, split = [], {"train": [], "val": []}
    for scene, batch in groupby(episodes, lambda ep: ep.scene_id):
        if scene not in selected:
            continue
        path = root / f"{scene}.gs.ply"
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        t = perf_counter()
        batch = list(batch)
        camera = None
        if not all((args.output / e.episode_id / "source.json").exists() for e in batch):
            camera = Camera(path)
        for ep in batch:
            rows.append(write_episode(ep, camera, args.output, digest))
            split[ep.split].append(ep.episode_id)
        del camera
        print(scene, len(rows), round(perf_counter() - t, 2), "seconds", flush=True)
    for name, items in split.items():
        _publish(args.output / f"{name}.txt", "".join(i + "\n" for i in items))
    _publish(index, "".join(json.dumps(row) + "\n" for row in rows))
    print(
        json.dumps(
            {
                "scenes": len(selected),
                "frames": sum(r["num_frames"] for r in rows),
                "episodes": {name: len(items) for name, items in split.items()},
            }
        )
    )


if __name__ == "__main__":
    main()
