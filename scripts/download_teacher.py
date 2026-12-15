"""Fetch and verify ScaleNav and only the three auxiliary Wan components used."""

import argparse
import hashlib
import json
import math
from pathlib import Path

WAN_REVISION = "921dbaf3f1674a56f47e83fb80a34bac8a8f203e"
WAN_SHA256 = {
    "Wan2.2_VAE.pth": "20eb789667fa5e60e7516bf509512f6cb61f01b0aa0695eadaea930c13892b36",
    "models_t5_umt5-xxl-enc-bf16.pth": "7cace0da2b446bbbbc57d031ab6cf163a3d59b366da94e5afe36745b746fd81d",
    "google/umt5-xxl/spiece.model": "e3909a67b780650b35cf529ac782ad2b6b26e6d1f849d3fbb6a872905f452458",
    "google/umt5-xxl/tokenizer.json": "6e197b4d3dbd71da14b4eb255f4fa91c9c1f2068b20a2de2472967ca3d22602b",
    "google/umt5-xxl/tokenizer_config.json": "ed9a3a8b0faa71a70a32847e0435fe036e6e112d4df4edb7bb48a921e344dc05",
    "google/umt5-xxl/special_tokens_map.json": "7b8a9f5040adb67b5805abdfd42c1f8d0f3d0e711f10726580eb3789cd0ad61d",
}


def ensure_file(output: Path, repo: str, revision: str, name: str, expected: str, offline: bool):
    folder = output / repo.split("/")[-1]
    path = folder / name
    if not path.is_file() and not offline:
        from huggingface_hub import hf_hub_download

        hf_hub_download(repo_id=repo, revision=revision, filename=name, local_dir=folder)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch at {path}. Move the file aside and run again.")
    print(expected, path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scalenav", type=Path, required=True, help="Pinned upstream checkout")
    parser.add_argument("--output", type=Path, required=True, help="Parent of both model folders")
    parser.add_argument("--verify-only", action="store_true", help="Never access the network")
    args = parser.parse_args()
    manifest = json.loads((args.scalenav / "docs/checkpoint-download-manifest.json").read_text())
    revision = "8808b3589142b52e3bf0719aa0ecff8f86715a4a"
    if manifest["huggingface"] != {"repository": "Yangyihui/ScaleNav", "revision": revision}:
        raise ValueError("Unsupported ScaleNav revision")
    for entry in manifest["files"]:
        name = entry["path"]
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(f"Invalid checkpoint path {name}")
        ensure_file(
            args.output, "Yangyihui/ScaleNav", revision, name, entry["sha256"], args.verify_only
        )
    for name, expected in WAN_SHA256.items():
        ensure_file(
            args.output, "Wan-AI/Wan2.2-TI2V-5B", WAN_REVISION, name, expected, args.verify_only
        )
    model = args.output / "ScaleNav/transformer/diffusion_pytorch_model.safetensors"
    with model.open("rb") as stream:
        header = json.loads(stream.read(int.from_bytes(stream.read(8), "little")))
    tensors = [entry for key, entry in header.items() if key != "__metadata__"]
    print("DiT tensors", len(tensors), "parameters", sum(math.prod(t["shape"]) for t in tensors))


if __name__ == "__main__":
    main()
