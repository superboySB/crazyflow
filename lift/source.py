"""Fetch only the files required to run the fixed upstream environment."""

import argparse
import concurrent.futures
import hashlib
import os
import sys
import time
from pathlib import Path
from urllib.request import urlopen

REV = "fca7b6e05f3b5e816be7c982c91d69eb92925f91"
ORIGIN = f"https://raw.githubusercontent.com/IMRCLab/CrazyMARL/{REV}/"
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "outputs/upstream"


def verify(path, digest):
    return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest


def fetch(entry, offline):
    digest, name = entry.split()
    path = SRC / name
    if verify(path, digest):
        return
    if offline:
        raise FileNotFoundError(f"Missing or changed {name}. Run ./marl fetch.")
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        try:
            with urlopen(ORIGIN + name, timeout=35) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Upstream checksum mismatch for {name}")
            path.write_bytes(data)
            return
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def prepare(offline=True):
    entries = (ROOT / "lock/official.sha256").read_text().splitlines()
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda e: fetch(e, offline), entries))
    sys.path.insert(0, str(SRC))


def start():
    prepare()
    # Upstream loads MJCF meshes and experiment YAML relative to its CWD.
    os.chdir(SRC)


def resolve(target):
    return ROOT / target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    prepare(parser.parse_args().offline)
    print("CrazyMARL", REV, "verified")
