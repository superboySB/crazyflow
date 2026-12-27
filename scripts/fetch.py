"""Retrieve immutable upstream releases. No upstream files are committed here."""

import hashlib
import shutil
import tarfile
import tempfile
import time
from pathlib import Path
from urllib.request import urlopen

ROOT = Path("/deps")
SOURCES = {
    "Flare": (
        "BEI11HAI/Flare",
        "41f03b94f2f724205e5e24617010467aae2a3f98",
        "be1eb1b972350d7d6f666ff054686c5c85cab2ddf3b601878003a5d527709f0c",
    ),
    "Genesis": (
        "Genesis-Embodied-AI/Genesis",
        "382cf4ca12c0c142adcf2fa7675eef65caf0c661",
        "2f01026985db23ce3708d60bff07718d70a77f92f8ab3f912e7434c450c1b4e1",
    ),
    "rsl": (
        "leggedrobotics/rsl_rl",
        "5f1c312ee9c676ed7b33affb7730b2a5379c0888",
        "e07ddcaea04e9c0f188ffb5e685d490e37765e621bdb7ced11793a39007ac2bb",
    ),
}


def install(name, repo, commit, digest):
    url = f"https://codeload.github.com/{repo}/tar.gz/{commit}"
    print(f"Fetching {repo} {commit}")
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        out = Path(tmp) / "snapshot.tar.gz"
        for attempt in range(4):
            try:
                with urlopen(url, timeout=180) as r, out.open("wb") as stream:
                    shutil.copyfileobj(r, stream)
                break
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(3 * (attempt + 1))
        with out.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Archive SHA-256 mismatch in {repo} at {commit}")
        with tarfile.open(out) as archive:
            archive.extractall(tmp, filter="data")
        (folder,) = Path(tmp).glob(f"*-{commit}")
        folder.rename(ROOT / name)


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    for name, args in SOURCES.items():
        install(name, *args)
