"""Build small official video/action VAE caches and exercise both posttrain loaders."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.parse import quote

import numpy as np

from scale_nav.data import load_episodes

VAE_SHA256 = "20eb789667fa5e60e7516bf509512f6cb61f01b0aa0695eadaea930c13892b36"


def select_actions(source, simulation, run, scene, count):
    """Freeze a scene-local train-only subset independent of ongoing replay jobs."""
    train = set((simulation / "train.txt").read_text().splitlines())
    expected = [ep for ep in load_episodes(source, split="train") if ep.scene_id == scene][:count]
    if len(expected) != count or not all(ep.episode_id in train for ep in expected):
        raise ValueError(f"Missing {count} training replays for scene {scene}")
    rows = {
        r["key"]: r
        for r in map(json.loads, (simulation / "awm_meta.jsonl").read_text().splitlines())
    }
    fingerprints = {}
    for ep in expected:
        key = ep.episode_id
        row = rows[key]
        if (
            row["scene"] != scene
            or row["episode"] != quote(key, safe="")
            or row["canonical"] != ep.instruction
            or row["num_frames"] != len(ep.positions)
            or row["actions"] != f"{key}/actions.npy"
            or row["video"] != f"{key}/video.mp4"
        ):
            raise ValueError(f"Metadata does not match released trajectory {key}")
        actions = np.load(simulation / row["actions"], allow_pickle=False)
        np.testing.assert_array_equal(actions, ep.actions)
        with (simulation / row["video"]).open("rb") as video:
            fingerprints[key] = hashlib.file_digest(video, "sha256").hexdigest()
    hashes = run / "video_sha256.json"
    if hashes.exists() and json.loads(hashes.read_bytes()) != fingerprints:
        raise ValueError("Replay videos changed. Select a new run directory.")
    hashes.write_text(json.dumps(fingerprints, indent=2) + "\n")
    (run / "train.txt").write_text("".join(key + "\n" for key in fingerprints))
    (run / "awm_meta.jsonl").write_text(
        "".join(json.dumps(rows[key]) + "\n" for key in fingerprints)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="ScaleNav checkout")
    parser.add_argument(
        "--data", type=Path, required=True, help="Contains internet/ and simulation/"
    )
    parser.add_argument(
        "--base-model", type=Path, required=True, help="Wan directory with Wan2.2_VAE.pth"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scene", default="0007_840137")
    parser.add_argument("--count", type=int, choices=(2, 3, 4), default=4)
    args = parser.parse_args()
    source, data, model, run = (
        p.resolve() for p in (args.source, args.data, args.base_model, args.output)
    )
    if (
        run == data
        or run.is_relative_to(data / "simulation")
        or run.is_relative_to(data / "internet")
    ):
        parser.error("Use a separate output directory")
    run.mkdir(exist_ok=True, parents=True)
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join([str(source / "src"), os.environ.get("PYTHONPATH", "")]),
    )
    select_actions(source, data / "simulation", run, args.scene, args.count)
    (run / "internet").mkdir(exist_ok=True)
    for name in ("videos.jsonl.gz", "train-smoke.tar"):
        shutil.copyfile(data / "internet" / name, run / "internet" / name)

    def invoke(module, *argv):
        cmd = [sys.executable, "-m", module, *map(str, argv)]
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, check=True, env=env)

    invoke("scale_nav.assets", "internet", "--source", source, "--output", run, "--smoke")
    meta, split = run / "awm_meta.jsonl", run / "train.txt"
    video, action = run / "video-cache", run / "action-cache"
    common = ("--pretrained_model_path", model, "--encode_batch_size", 4)
    invoke(
        "awm.scripts.precompute_nav_t2v_latents",
        "--config",
        run / "internet/smoke/train.yaml",
        "--output_dir",
        video,
        *common,
    )
    invoke(
        "awm.scripts.precompute_nav_wam_latents",
        "--meta_path",
        meta,
        "--split_file",
        split,
        "--data_root",
        data / "simulation",
        "--output_dir",
        action,
        *common,
    )
    summary = {}
    for folder, field, count in [
        (video, "cached_samples", 17),
        (action, "cached_episodes", args.count),
    ]:
        manifest = json.loads((folder / "manifest.json").read_bytes())
        if (
            not manifest["complete"]
            or manifest[field] != count
            or manifest["encoder"]["vae_sha256"] != VAE_SHA256
        ):
            raise ValueError(f"Unexpected VAE checksum or cache coverage in {folder}")
        summary[folder.name] = {field: count, "chunks": manifest["cached_chunks"]}
    invoke(
        "awm.cli",
        "train",
        "--stage",
        "posttrain",
        "--base-model",
        model,
        "--video-cache",
        video,
        "--action-cache",
        action,
        "--action-meta",
        meta,
        "--action-split",
        split,
        "--output",
        run / "check-data",
        "--check-data",
        "--workers",
        0,
    )
    summary["posttrain_check_data"] = True
    (run / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
