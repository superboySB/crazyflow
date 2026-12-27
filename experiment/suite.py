"""Replay the complete training matrix, including different batch sizes and schedules."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("outputs/repeat"))
    parser.add_argument("--only")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    configs = sorted(Path("release").glob("fit-*/config.json"))
    if args.only:
        configs = [p for p in configs if p.parent.name == args.only]
    if not configs:
        parser.error("No matching published configuration")
    for src in configs:
        cfg = json.loads(src.read_text())
        cmd = [sys.executable, "-m", "experiment.train", "--out", str(args.out / src.parent.name)]
        for option in ("steps", "envs", "seed", "lr"):
            if option in cfg:
                cmd.extend(["--" + option, str(cfg[option])])
        if cfg.get("nominal"):
            cmd.append("--nominal")
        print(" ".join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
