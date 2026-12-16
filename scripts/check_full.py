"""Audit a published full replay and student pack against the original annotations."""

import argparse
import json
from pathlib import Path

import numpy as np

from scale_nav.short_vln import WINDOW, decode
from scripts.replay_full import full_scenes, sha256


def audit(source, output, scenes=None, decode_all=False):
    pack = output / "pack"
    sim = output / "simulation"
    groups = full_scenes(source)
    episodes = [e for batch in groups.values() for e in batch]
    hashes = json.loads((pack / "checksums.json").read_text())
    for path in (
        sim / "awm_meta.jsonl",
        sim / "train.txt",
        sim / "val.txt",
        pack / "rgb.npy",
        pack / "labels.npz",
        pack / "manifest.json",
    ):
        if hashes[path.name] != sha256(path):
            raise ValueError(f"Checksum mismatch in {path}")
    for scene, batch in groups.items():
        receipt = json.loads((output / "rendered" / f"{scene}.json").read_text())
        if receipt["episodes"] != [e.episode_id for e in batch]:
            raise ValueError(f"Wrong coverage of {scene}")
        if scenes and receipt["sha256"] != (scenes / f"{scene}.gs.sha256").read_text().strip():
            raise ValueError(f"Scene receipt mismatch in {scene}")
    manifest = json.loads((pack / "manifest.json").read_text())
    metadata = [json.loads(line) for line in (sim / "awm_meta.jsonl").read_text().splitlines()]
    for split in ("train", "val"):
        keys = (sim / f"{split}.txt").read_text().splitlines()
        expected = [e for e in episodes if e.split == split]
        counts = {
            "episodes": len(expected),
            "frames": sum(len(e.positions) for e in expected),
            "scenes": len({e.scene_id for e in expected}),
            "instructions": len({e.instruction for e in expected}),
            "windows": sum(len(e.positions) - WINDOW + 1 for e in expected),
        }
        if keys != [e.episode_id for e in expected] or counts != manifest["summary"][split]:
            raise ValueError(f"Wrong {split} index or summary")

    rgb = np.load(pack / "rgb.npy", mmap_mode="r", allow_pickle=False)
    n = sum(len(ep.positions) for ep in episodes)
    if rgb.shape != (n, 3, 144, 256) or rgb.dtype != np.uint8:
        raise ValueError(f"Unexpected RGB array {rgb.shape} {rgb.dtype}")
    with np.load(pack / "labels.npz", allow_pickle=False) as labels:
        prev, action, stop = (labels[key] for key in ("prev", "action", "stop"))
    if prev.shape != (n, 3) or action.shape != prev.shape or stop.shape != (n,):
        raise ValueError("Bad label shapes")

    low, start, decoded = {}, 0, 0
    for ep, row, source_row in zip(episodes, manifest["episodes"], metadata, strict=True):
        key = ep.episode_id
        end = start + len(ep.positions)
        if (
            source_row["key"] != key
            or source_row["num_frames"] != end - start
            or source_row["canonical"] != ep.instruction
            or source_row["video"] != f"{key}/video.mp4"
            or source_row["actions"] != f"{key}/actions.npy"
            or row["key"] != key
            or row["scene"] != ep.scene_id
            or row["split"] != ep.split
            or row["instruction"] != ep.instruction
            or row["start"] != start
            or row["frames"] != end - start
        ):
            raise ValueError(f"Metadata or order mismatch for {key}")
        if (
            prev[start].any()
            or action[end - 1].any()
            or stop[start : end - 1].any()
            or not stop[end - 1]
        ):
            raise ValueError(f"Incorrect reset or terminal markers for {key}")
        np.testing.assert_array_equal(prev[start + 1 : end], ep.actions)
        np.testing.assert_array_equal(action[start : end - 1], ep.actions)
        evidence = sim / key / "low_contrast.json"
        if evidence.exists():
            low[key] = json.loads(evidence.read_text())
            for entry in low[key]:
                frame = entry["frame"]
                if not (0 <= frame < end - start and 0 <= entry["std"] < 1 and entry["max"] > 0):
                    raise ValueError(f"Invalid contrast record for {key}")
                np.testing.assert_array_equal(entry["camera_position"], ep.camera_positions[frame])
        if decode_all or key in low:
            images, digest = decode(sim / key, ep)
            if digest != row["video_sha256"] or not np.array_equal(images, rgb[start:end]):
                raise ValueError(f"Packed RGB differs from decoded demonstration {key}")
            decoded += len(images)
        start = end
    return {
        "summary": manifest["summary"],
        "frames": n,
        "actions": n - len(episodes),
        "decoded_frames_checked": decoded,
        "sha256": hashes,
        "low_contrast_frames": sum(map(len, low.values())),
        "low_contrast": low,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Full data root")
    parser.add_argument("--scenes", type=Path, help="Check conversion SHA-256 sidecars")
    parser.add_argument("--decode-all", action="store_true", help="Compare all pixels to video")
    args = parser.parse_args()
    print(json.dumps(audit(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
