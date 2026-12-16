"""Fetch public NAV3 weights at pinned revisions and verify every file locally."""

import argparse
import json
from pathlib import Path

from scale_nav.data import verify_file
from scripts.cache_language import MODEL_SHA256
from scripts.download_teacher import WAN_SHA256

LOCK = Path(__file__).resolve().parents[1] / "versions.lock.json"
DINO_REVISION = "f9e44c814b77203eaa57a6bdbbd535f21ede1415"
DINO_SHA256 = {
    "config.json": "f7ff4cfa73d2f70647dbf6950541ad25d73082d54c2e7e9bded160c7656b2a70",
    "preprocessor_config.json": "14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828",
    "model.safetensors": "d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841",
}
MODELS = {
    "dinov2": ("facebook/dinov2-base", DINO_SHA256),
    "siglip": ("google/siglip-base-patch16-224", MODEL_SHA256),
    "umt5": ("Wan-AI/Wan2.2-TI2V-5B", {k: v for k, v in WAN_SHA256.items() if "umt5" in k}),
}


def fetch(root, models, offline):
    revisions = json.loads(LOCK.read_bytes())
    revisions.setdefault("facebook/dinov2-base", DINO_REVISION)
    for name in models:
        repo, files = MODELS[name]
        folder = root / "models" / repo.split("/")[-1]
        print(repo, revisions[repo], flush=True)
        for filename, sha in files.items():
            path = folder / filename
            if not path.exists() and not offline:
                from huggingface_hub import hf_hub_download

                hf_hub_download(
                    repo_id=repo,
                    revision=revisions[repo],
                    filename=filename,
                    token=False,
                    local_dir=folder,
                    cache_dir=root / "cache" / "hf",
                )
            verify_file(path, {"sha256": sha})
            print(sha, path, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Data volume containing models/")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    fetch(args.root, args.models, args.verify_only)
