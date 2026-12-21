"""Fetch the exact sources selected in versions.lock.json without host Python or Git."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

LOCK = Path(__file__).resolve().parents[1] / "versions.lock.json"
SOURCES = {
    "MachEmbodied/ScaleNav": "ScaleNav",
    "vanwayplus/open_solved_jepa": "open_solved_jepa",
    "vanwayplus/open_solved_jepa@centered": "centered_osj",
    "zju3dv/SADL": "SADL",
}


def checkout(key, dest, revision):
    if not dest.exists():
        repo = key.split("@", 1)[0]
        with TemporaryDirectory(dir=dest.parent) as stage:
            folder = Path(stage) / "source"
            subprocess.run(["git", "init", "-q", folder], check=True)
            subprocess.run(
                [
                    "git",
                    "-C",
                    folder,
                    "fetch",
                    "-q",
                    "--depth=1",
                    f"https://github.com/{repo}.git",
                    revision,
                ],
                check=True,
            )
            subprocess.run(
                ["git", "-C", folder, "checkout", "-q", "--detach", revision], check=True
            )
            folder.rename(dest)
    if not (dest / ".git").exists():
        raise ValueError(f"Expected a pinned Git checkout at {dest}. Refusing to replace it.")
    actual = subprocess.check_output(["git", "-C", dest, "rev-parse", "HEAD"], text=True).strip()
    if actual != revision:
        raise ValueError(f"Expected {key} {revision} in {dest}, got {actual}")
    print(key, actual, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metric", action="store_true", help="Also fetch both JEPA revisions and SADL"
    )
    args = parser.parse_args()
    versions = json.loads(LOCK.read_bytes())
    for key, folder in SOURCES.items():
        if args.metric or folder == "ScaleNav":
            checkout(key, Path("/nav/refs") / folder, versions[key])
