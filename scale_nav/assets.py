"""Fetch the ScaleNav scene subsets, or prepare licensed InteriorGS scenes."""

from __future__ import annotations

import argparse
import hashlib
import json
import runpy
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .data import load_benchmark, load_episodes, verify_file

PUBLIC = Path(__file__).with_name("public_scenes.json")


def public_files(benchmark, selection="public"):
    """Yield (HF source, remote path, output path, expected digest) records."""
    upstream = benchmark["upstream"]
    nav, gs = upstream["navmeshes"], upstream["scenes"]
    for scene, assets in benchmark["assets"].items():
        yield (
            nav,
            f"{nav['prefix']}/{scene}.navmesh",
            f"navmeshes/{scene}.navmesh",
            assets["navmesh"],
        )
        if selection != "navmeshes" and scene in gs["paths"]:
            path = f"{gs['paths'][scene]}/interior_{scene}.gs.ply"
            yield gs, path, f"scenes/{scene}.gs.ply", assets["gs.ply"]
    if selection != "navmeshes":
        repo = json.loads(PUBLIC.read_bytes())
        for scene, assets in repo["scenes"].items():
            if selection == "public":
                yield repo, assets["gs.ply"]["path"], f"scenes/{scene}.gs.ply", assets["gs.ply"]
            yield repo, assets["navmesh"]["path"], f"navmeshes/{scene}.navmesh", assets["navmesh"]


def _fetch(record, output, verify_only):
    source, remote, name, expected = record
    dest = output / name
    if not dest.exists() and not verify_only:
        dest.parent.mkdir(parents=True, exist_ok=True)
        temp = dest.with_name(dest.name + ".part")
        url = f"https://huggingface.co/datasets/{source['repo_id']}/resolve/{source['revision']}/{remote}"
        if not temp.exists() or temp.stat().st_size < expected["bytes"]:
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--connect-timeout",
                    "20",
                    "--retry",
                    "4",
                    "--retry-all-errors",
                    "--continue-at",
                    "-",
                    "--output",
                    str(temp),
                    url,
                ],
                check=True,
            )
        verify_file(temp, expected)
        temp.replace(dest)
    else:
        verify_file(dest, expected)
    print(f"Verified {name}", flush=True)


def _internet(args):
    manifest = args.source / "annotations/internet-media.json"
    verify_file(
        manifest, {"sha256": "ecb906c76756bac4f4927f3c077ca56e155e96960d09fdb20e558d36fef3428b"}
    )
    repo = json.loads(manifest.read_bytes())
    packs = [x for x in repo["files"] if (x["path"] == repo["smoke_file"]) == args.smoke]
    for item in [repo["index"], *packs]:
        _fetch((repo, item["path"], item["path"], item), args.output, args.verify_only)
    if not args.verify_only:
        script = args.source / "scripts/prepare_data.py"
        verify_file(
            script, {"sha256": "d9fd099d58af744e314c979146f83c72945e088acad963113ea35d2f57b5e684"}
        )
        subset = "smoke" if args.smoke else "full"
        # Released clips are already 4 Hz. Reuse the upstream archive verifier
        # and label writer without invoking the optional source-video transcoder.
        runpy.run_path(str(script))["prepare_internet"](
            argparse.Namespace(
                source=args.output.resolve(),
                output=(args.output / "internet" / subset).resolve(),
                instructions="goto",
                subset=subset,
                split="all",
                limit=None,
                from_upstream=False,
                download=False,
            )
        )


def _interiorgs(args, benchmark, selected):
    """Use pinned upstream converters. Training scenes have no published output hash."""
    source = benchmark["upstream"]["labels"]
    if not args.verify_only:
        from huggingface_hub import hf_hub_download

        script = args.source / "scripts/prepare_gs_assets.py"
        verify_file(
            script, {"sha256": "d9571e5b8a03bf17b86879cbf7ea171a56c4bd0e4e0a7bdb260e2e1229702982"}
        )
        reconstruct = runpy.run_path(str(script))["reconstruct_runtime_gs"]

    def download(name):
        return Path(
            hf_hub_download(
                source["repo_id"],
                filename=name,
                revision=source["revision"],
                repo_type="dataset",
                local_dir=args.output / "interiorgs",
                token=True,
            )
        )

    for scene in sorted(selected):
        dest = args.output / "scenes" / f"{scene}.gs.ply"
        if not args.verify_only:
            dest.parent.mkdir(parents=True, exist_ok=True)
        if scene in benchmark["assets"]:
            files = benchmark["assets"][scene]
            labels = args.output / "labels" / f"{scene}.json"
            if not labels.exists() and not args.verify_only:
                labels.parent.mkdir(parents=True, exist_ok=True)
                raw = download(f"{scene}/labels.json")
                verify_file(raw, files["labels.json"])
                labels.write_bytes(raw.read_bytes())
            verify_file(labels, files["labels.json"])
            if not dest.exists() and not args.verify_only:
                expected = files["gs.ply"]
                reconstruct(
                    download(f"{scene}/3dgs_compressed.ply"),
                    dest,
                    expected_sha256=expected["sha256"],
                    expected_bytes=expected["bytes"],
                    converter=args.converter,
                )
            verify_file(dest, files["gs.ply"])
        else:
            receipt = dest.with_suffix(".sha256")
            if not dest.exists() and not args.verify_only:
                raw = download(f"{scene}/3dgs_compressed.ply")
                # Same Y-up transform as ScaleNav scripts/prepare_data.py:prepare_simulation.
                temp = dest.with_suffix(".partial.ply")
                subprocess.run(
                    [args.converter, str(raw), "--rotate", "90,0,0", str(temp)], check=True
                )
                with temp.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                receipt.write_text(digest + "\n")
                temp.replace(dest)
            verify_file(dest, {"sha256": receipt.read_text().strip()})
        print(f"Verified full scene {scene}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection", choices=("public", "navmeshes", "full", "internet"))
    parser.add_argument("--source", required=True, type=Path, help="Pinned ScaleNav checkout")
    parser.add_argument("--output", required=True, type=Path, help="Asset root")
    parser.add_argument("--scene", action="append", help="Restrict to one scene, repeatable")
    parser.add_argument("--smoke", action="store_true", help="Only the small Internet pack")
    parser.add_argument(
        "--verify-only", action="store_true", help="Check existing files without network access"
    )
    parser.add_argument("--converter", default="splat-transform")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.selection == "internet":
        if args.scene:
            parser.error("Internet clips have no InteriorGS scene IDs")
        _internet(args)
        return
    if args.smoke:
        parser.error("--smoke applies to internet only. Use --scene for scene selection.")
    benchmark = load_benchmark(args.source)
    records = list(public_files(benchmark, args.selection))
    available = {Path(record[2]).name.split(".")[0] for record in records}
    if args.selection == "full":
        if not args.verify_only:
            from huggingface_hub import get_token

            if not get_token():
                parser.error(
                    "Full preparation needs an authorized InteriorGS account. Run hf auth login."
                )
        available.update(ep.scene_id for ep in load_episodes(args.source))
    selected = set(args.scene or available)
    if selected - available:
        parser.error(f"Unknown scene(s) for this selection: {sorted(selected - available)}")
    if args.selection != "navmeshes" and not args.verify_only:
        source_tag = args.output / "scenes" / ".source"
        if source_tag.exists() and source_tag.read_text().strip() != args.selection:
            parser.error("Use separate output roots for public and full scenes")
        if (
            args.selection == "full"
            and not source_tag.exists()
            and any(source_tag.parent.glob("*.ply"))
        ):
            parser.error("Choose a fresh full output directory to avoid mixing scene sources")
        source_tag.parent.mkdir(parents=True, exist_ok=True)
        source_tag.write_text(args.selection + "\n")
    todo = [r for r in records if Path(r[2]).name.split(".")[0] in selected]
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(lambda record: _fetch(record, args.output, args.verify_only), todo))
    if args.selection == "full":
        _interiorgs(args, benchmark, selected)


if __name__ == "__main__":
    main()
