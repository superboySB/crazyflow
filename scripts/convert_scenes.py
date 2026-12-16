"""Offline CPU conversion of InteriorGS downloads, in ScaleNav's Habitat Y-up frame.

Run docker/scene-tools.sh in the container and use the PATH it prints. Pass
--root the output directory of scripts/download_interior.py. Its inputs.json
lists source digests. Only verified PLYs are published into scenes/, so a
concurrent renderer can safely glob *.gs.ply. Restart with the same arguments
to revalidate and repair. --verify-only never writes and needs no Node runtime.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import runpy
import shutil
import subprocess
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scale_nav.data import load_benchmark, load_episodes, verify_file


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def validate(vertices):
    # Opacity is stored in logit space. +/-inf are valid for probabilities 0 and 1.
    index = vertices.dtype.names.index("opacity")
    for start in range(0, len(vertices), 65536):
        rows = vertices[start : start + 65536].view("<f4").reshape(-1, len(vertices.dtype.names))
        finite = np.isfinite(rows)
        finite[:, index] = ~np.isnan(rows[:, index])
        if not finite.all():
            raise ValueError("Invalid Gaussian attributes")


def convert(args, tool, scene, src, expected, public):
    root = args.root
    target = root / "scenes" / f"{scene}.gs.ply"
    checksum = target.with_suffix(".sha256")
    receipt = root / "conversion" / f"{scene}.json"
    start = time.monotonic()
    raw_spec = expected if public else args.inputs[f"raw/{scene}/3dgs_compressed.ply"]
    verify_file(src, raw_spec)
    raw_sha = raw_spec["sha256"]
    if target.is_file():
        try:
            previous = json.loads(receipt.read_bytes())
            if previous["scene"] != scene or previous["source_sha256"] != raw_sha:
                raise ValueError("Source digest or scene changed")
            if expected and any(previous[k] != expected[k] for k in ("sha256", "bytes")):
                raise ValueError("Receipt differs from published benchmark")
            verify_file(target, previous)
            if checksum.read_text().strip() != previous["sha256"]:
                raise ValueError("Checksum file disagrees with receipt")
            return {"scene": scene, "status": "verified"}
        except (FileNotFoundError, KeyError, ValueError):
            if args.verify_only:
                raise
    if args.verify_only:
        raise FileNotFoundError(target)

    with TemporaryDirectory(prefix=scene + "-", dir=receipt.parent) as folder:
        temp = Path(folder) / "result.ply"
        if public:
            shutil.copyfile(src, temp)
        elif expected:
            tool["reconstruct_runtime_gs"](
                src,
                temp,
                expected_sha256=expected["sha256"],
                expected_bytes=expected["bytes"],
                converter=args.converter,
            )
        else:
            # ScaleNav's simulation converter keeps higher-order SH. The benchmark
            # conversion above zeroes them. +90 maps (x,y,z) to (x,z,-y).
            subprocess.run(
                [args.converter, src, "--rotate", "90,0,0", temp],
                check=True,
                timeout=600,
                capture_output=True,
            )
        vertices = tool["_read_vertices"](temp)
        validate(vertices)
        result = {
            "scene": scene,
            "source_sha256": raw_sha,
            "sha256": digest(temp),
            "bytes": temp.stat().st_size,
            "gaussians": len(vertices),
            "method": "public" if public else "benchmark" if expected else "simulation",
        }
        if expected and any(result[k] != expected[k] for k in ("sha256", "bytes")):
            raise ValueError("Benchmark output differs from published PLY")
        for dest, value in [(checksum, result["sha256"]), (receipt, json.dumps(result))]:
            partial = Path(folder) / dest.name
            partial.write_text(value + "\n")
            partial.replace(dest)
        temp.replace(target)
        return {**result, "status": "converted", "seconds": round(time.monotonic() - start, 2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Pinned ScaleNav checkout")
    parser.add_argument(
        "--root", type=Path, required=True, help="Contains raw/, scenes/, inputs.json"
    )
    parser.add_argument(
        "--public", type=Path, help="Directory containing the six public .gs.ply files"
    )
    parser.add_argument("--inputs", type=Path, help="Defaults to ROOT/inputs.json")
    parser.add_argument("--converter", default="splat-transform")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--scene", action="append", help="Process only these scene IDs")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true")
    mode.add_argument("--watch", action="store_true", help="Wait for files to be atomically staged")
    args = parser.parse_args()
    upstream = args.source / "scripts/prepare_gs_assets.py"
    verify_file(
        upstream, {"sha256": "d9571e5b8a03bf17b86879cbf7ea171a56c4bd0e4e0a7bdb260e2e1229702982"}
    )
    tool = runpy.run_path(str(upstream))
    manifest = args.inputs or args.root / "inputs.json"
    args.inputs = {x["dest"]: x for x in json.loads(manifest.read_bytes())}
    benchmark = load_benchmark(args.source)
    train = {ep.scene_id for ep in load_episodes(args.source)}
    scenes = sorted(train) + sorted(set(benchmark["assets"]) - train)
    if args.scene:
        unknown = set(args.scene) - set(scenes)
        if unknown:
            parser.error(f"Unknown scenes: {sorted(unknown)}")
        scenes = [s for s in scenes if s in args.scene]
    if not args.verify_only:
        for name in ("scenes", "conversion"):
            (args.root / name).mkdir(parents=True, exist_ok=True)
    pending = {}
    for scene in scenes:
        public = bool(args.public and scene in benchmark["upstream"]["scenes"]["paths"])
        src = (
            args.public / f"{scene}.gs.ply"
            if public
            else args.root / "raw" / scene / "3dgs_compressed.ply"
        )
        if not public and str(src.relative_to(args.root)) not in args.inputs:
            parser.error(
                f"Missing digest for {src} in {manifest}. Pass --public for public assets."
            )
        pending[scene] = src, benchmark["assets"].get(scene, {}).get("gs.ply"), public
    failures, running = [], {}
    print(f"Checking {len(scenes)} scenes with {args.workers} workers", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        while pending or running:
            raw_dirs = {p.name for p in (args.root / "raw").glob("*")} if args.watch else set()
            for scene, job in list(pending.items()):
                if len(running) >= args.workers:
                    break
                src, _, public = job
                if args.watch and not public and (scene not in raw_dirs or not src.is_file()):
                    continue
                running[pool.submit(convert, args, tool, scene, *job)] = scene
                del pending[scene]
            if not running:
                time.sleep(5)
                continue
            for future in wait(running, return_when=FIRST_COMPLETED).done:
                scene = running.pop(future)
                try:
                    print(json.dumps(future.result()), flush=True)
                except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
                    failures.append(scene)
                    detail = getattr(exc, "stderr", b"") or b""
                    print(f"Failed {scene}: {exc} {detail[-500:]}", flush=True)
    if failures:
        raise SystemExit(f"Failed: {failures}")
    print(f"Verified all {len(scenes)} scenes")


if __name__ == "__main__":
    main()
