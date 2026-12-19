"""Fetch exact upstream student modules and verify pretrained weights on a data volume."""

import argparse
import json
import subprocess
from pathlib import Path

from huggingface_hub import hf_hub_download

from scale_nav.data import verify_file
from scripts.cache_language import MODEL_SHA256

LOCK = Path(__file__).resolve().parents[1] / "versions.lock.json"


def checkout(root, repository, revision, folder=None):
    ref = root / "refs" / (folder or repository.split("/")[1])
    if not ref.exists():
        subprocess.run(
            ["git", "clone", f"https://github.com/{repository}.git", str(ref)], check=True
        )
        subprocess.run(["git", "-C", str(ref), "checkout", "--detach", revision], check=True)
    head = subprocess.check_output(["git", "-C", str(ref), "rev-parse", "HEAD"], text=True).strip()
    if head != revision:
        raise ValueError(f"Expected {revision} in {ref}, found {head}")


def fetch(root):
    lock = json.loads(LOCK.read_bytes())
    for repository in ("vanwayplus/open_solved_jepa", "zju3dv/SADL"):
        checkout(root, repository, lock[repository])
    checkout(
        root,
        "vanwayplus/open_solved_jepa",
        lock["vanwayplus/open_solved_jepa@centered"],
        "centered_osj",
    )
    models = root / "models"
    models.mkdir(parents=True, exist_ok=True)
    siglip = "google/siglip-base-patch16-224"
    path = models / siglip.split("/")[1]
    for filename, digest in MODEL_SHA256.items():
        if not (path / filename).exists():
            hf_hub_download(
                siglip,
                filename,
                revision=lock[siglip],
                local_dir=path,
                cache_dir=root / "cache" / "hf",
            )
        verify_file(path / filename, {"sha256": digest})
    resnet = "resnet18-f37072fd.pth"
    target = models / resnet
    spec = lock[f"torchvision/{resnet}"]
    if not target.exists():
        temp = target.with_suffix(".part")
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "4",
                "-o",
                str(temp),
                f"https://download.pytorch.org/models/{resnet}",
            ],
            check=True,
        )
        verify_file(temp, spec)
        temp.replace(target)
    verify_file(target, spec)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    fetch(parser.parse_args().root.resolve())
