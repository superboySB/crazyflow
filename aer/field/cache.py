"""Create the compact camera cache from ScaleNav's verified simulation RGB pack."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


def resize(rgb: np.ndarray) -> np.ndarray:
    """Downsample the upstream RGB pack, without a frozen image encoder."""
    return np.asarray(
        Image.fromarray(rgb.transpose(1, 2, 0)).resize((96, 64), Image.Resampling.BILINEAR)
    ).transpose(2, 0, 1)


def prepare(nav: Path, target: Path) -> None:
    """Stream the packed images in order, verifying every byte as it is read."""
    pack = nav / "data/full/pack"
    checks = json.loads((pack / "checksums.json").read_text())
    source = pack / "rgb.npy"
    rgb = np.load(source, mmap_mode="r")
    if rgb.shape != (103501, 3, 144, 256) or rgb.dtype != np.uint8:
        raise ValueError("Expected the full 512x288 camera at half resolution")
    target.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with source.open("rb") as handle:
        digest.update(handle.read(rgb.offset))
    small = np.empty((len(rgb), 3, 64, 96), dtype=np.uint8)
    for i in range(0, len(rgb), 512):
        chunk = np.array(rgb[i : i + 512])
        digest.update(chunk.tobytes())
        small[i : i + len(chunk)] = np.stack([resize(image) for image in chunk])
        if i % 10240 == 0:
            print(i, flush=True)
    if digest.hexdigest() != checks["rgb.npy"]:
        raise ValueError("Pack verification failed")
    with target.with_suffix(".tmp").open("wb") as handle:
        np.save(handle, small)
    target.with_suffix(".tmp").replace(target)
    print("Prepared", target, small.shape, digest.hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nav", type=Path, default=Path("/nav"))
    p.add_argument("--out", type=Path, default=Path("/nav/runs/field/camera.npy"))
    args = p.parse_args()
    prepare(args.nav, args.out)
