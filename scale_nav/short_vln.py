"""Select short, scene-disjoint ScaleNav demonstrations and pack decoded RGB."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .data import load_episodes

WINDOW = 4
MAX_STEPS = 60
MAX_METRES = 7.0


def resize_rgb(rgb):
    """Use the identical anti-aliased 2:1 resize in offline and online policies."""
    if rgb.dtype != np.uint8 or rgb.shape != (288, 512, 3):
        raise ValueError("Expected 512x288 uint8 RGB")
    image = Image.fromarray(rgb).resize((256, 144), Image.Resampling.BILINEAR)
    return np.array(image).transpose(2, 0, 1).copy()


def path_length(actions):
    return float(np.linalg.norm(actions[:, :2].astype(np.float64), axis=1).sum())


def select(episodes, available):
    selected = [
        ep
        for ep in episodes
        if ep.episode_id in available
        and WINDOW - 1 <= len(ep.actions) <= MAX_STEPS
        and path_length(ep.actions) <= MAX_METRES
    ]
    split_scenes = [{e.scene_id for e in selected if e.split == s} for s in ("train", "val")]
    if not all(split_scenes) or split_scenes[0] & split_scenes[1]:
        raise ValueError("Need nonempty, scene-disjoint train and val splits")
    if len({e.episode_id for e in selected}) != len(selected):
        raise ValueError("Duplicate episode")
    return selected


def windows(episodes, width=WINDOW):
    """Return all valid, overlapping indices. Never pad or cross episodes."""
    rows = []
    for ep in episodes:
        n, start = ep["frames"], ep["start"]
        if n < width:
            raise ValueError("Episode shorter than window")
        rows.append(np.lib.stride_tricks.sliding_window_view(np.arange(start, start + n), width))
    return np.concatenate(rows)


def frame_labels(actions):
    """BOS is physical zero. The final action slot is always masked out."""
    zeros = np.zeros((1, 3), dtype=np.float32)
    prev = np.concatenate((zeros, actions))
    curr = np.concatenate((actions, zeros))
    stop = np.zeros(len(curr), dtype=bool)
    stop[-1] = True
    return prev, curr, stop


def decode(folder, ep):
    import av

    source = json.loads((folder / "source.json").read_text())
    if (
        source["renderer"] != "crazyflow_splax"
        or source["split"] != ep.split
        or source["key"] != ep.episode_id
        or source["instruction"] != ep.instruction
    ):
        raise ValueError(f"Unexpected replay source for {ep.episode_id}")
    np.testing.assert_array_equal(np.load(folder / "actions.npy", allow_pickle=False), ep.actions)
    video = folder / "video.mp4"
    with video.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != source["files_sha256"]["video.mp4"]:
        raise ValueError(f"Video digest mismatch for {ep.episode_id}")
    with av.open(str(video)) as f:
        if f.streams.video[0].average_rate != 4:
            raise ValueError("Expected 4 Hz")
        frames = np.stack(
            [resize_rgb(frame.to_ndarray(format="rgb24")) for frame in f.decode(video=0)]
        )
    if len(frames) != len(ep.actions) + 1:
        raise ValueError(f"Frame count mismatch for {ep.episode_id}")
    return frames, digest


def pack(source, simulation, output):
    split = {s: set((simulation / (s + ".txt")).read_text().splitlines()) for s in ("train", "val")}
    episodes = select(load_episodes(source), split["train"] | split["val"])
    if split["train"] & split["val"] or any(e.episode_id not in split[e.split] for e in episodes):
        raise ValueError("Replay split disagrees with released annotations")
    output.mkdir(exist_ok=False, parents=True)
    n = sum(1 + len(ep.actions) for ep in episodes)
    rgb = np.lib.format.open_memmap(
        output / "rgb.npy", dtype=np.uint8, mode="w+", shape=(n, 3, 144, 256)
    )
    metadata, labels, start = [], [], 0
    for ep in episodes:
        images, digest = decode(simulation / ep.episode_id, ep)
        rgb[start : start + len(images)] = images
        metadata.append(
            {
                "key": ep.episode_id,
                "scene": ep.scene_id,
                "split": ep.split,
                "start": start,
                "frames": len(images),
                "instruction": ep.instruction,
                "length_m": path_length(ep.actions),
                "video_sha256": digest,
            }
        )
        labels.append(frame_labels(ep.actions))
        start += len(images)
        if len(metadata) % 50 == 0:
            print(f"Decoded {len(metadata)}/{len(episodes)} demonstrations", flush=True)
    rgb.flush()
    prev, action, stop = [np.concatenate(a) for a in zip(*labels, strict=True)]
    np.savez(output / "labels.npz", prev=prev, action=action, stop=stop)
    summary = {}
    for name in split:
        rows = [r for r in metadata if r["split"] == name]
        summary[name] = {
            "episodes": len(rows),
            "scenes": len({r["scene"] for r in rows}),
            "frames": sum(r["frames"] for r in rows),
            "windows": len(windows(rows)),
            "instructions": len({r["instruction"] for r in rows}),
        }
    manifest = {
        "max_steps": MAX_STEPS,
        "max_metres": MAX_METRES,
        "window": WINDOW,
        "fps": 4,
        "summary": summary,
        "episodes": metadata,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "simulation", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    pack(**vars(parser.parse_args()))
