"""Fetch and check the pinned PEAR simulator protocol and the public 27B checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from aer_pear.assets import download
from scale_nav.data import verify_file

REVISION = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
PEAR = "78dd35ea0d22f482785fc0a437306631407d8364"
TREE = "5d3d4cefed4403433451daf4b81bc98b9a81a58c1619af6eb9e9947a9cc72ab0"
BASE = Path("/nav/models/Qwen3.8-27B")


def check_pear(root):
    digest = hashlib.sha256()
    for f in sorted((root / "pear").rglob("*")):
        if f.is_file() and "__pycache__" not in f.parts:
            digest.update(
                f.relative_to(root).as_posix().encode()
                + b"\0"
                + hashlib.sha256(f.read_bytes()).digest()
            )
    if digest.hexdigest() != TREE:
        raise ValueError(f"PEAR source differs at {root}")


def upstream(root, fetch=True):
    if fetch and not (root / "pear").exists():
        root.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root.parent) as stage:
            archive = Path(stage) / "up.tar.gz"
            download("https://codeload.github.com/mit-han-lab/pear/tar.gz/" + PEAR, archive)
            with tarfile.open(archive) as bundle:
                bundle.extractall(stage, filter="data")
            src = Path(stage) / ("pear-" + PEAR)
            check_pear(src)
            root.mkdir(exist_ok=True)
            for name in ("LICENSE", "NOTICE", "pear"):
                (src / name).rename(root / name)
    check_pear(root)
    print("Verified PEAR", PEAR, flush=True)


def model(path, source, workers, config_only=False):
    manifest = Path(__file__).with_name("qwen.sha256").read_text().splitlines()
    url = (
        "https://modelscope.cn/models/Qwen/Qwen3.8-27B/resolve/master/"
        if source == "modelscope"
        else f"https://huggingface.co/Qwen/Qwen3.8-27B/resolve/{REVISION}/"
    )

    def one(line):
        sha, name = line.split()
        if config_only and name.endswith(".safetensors"):
            return
        expected = {"sha256": sha}
        target = path / name
        if source != "verify" and not target.exists():
            download(url + name, target, expected)
        else:
            verify_file(target, expected)
        print("Verified", name, flush=True)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, manifest))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("component", choices=["pear", "qwen", "all"])
    p.add_argument("--source", choices=["hf", "modelscope", "verify"], default="hf")
    p.add_argument("--root", type=Path, default=Path("/nav"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--config-only",
        action="store_true",
        help="Download tokenizer and configuration for a connectivity test",
    )
    a = p.parse_args()
    if a.component != "qwen":
        upstream(a.root / "refs/up", a.source != "verify")
    if a.component != "pear":
        model(a.root / "models" / BASE.name, a.source, a.workers, a.config_only)


if __name__ == "__main__":
    main()
