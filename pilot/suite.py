"""Repeat released training runs, in dependency order. Fail on accidental overwrite."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-dir", default="release")
    parser.add_argument("--out", default="outputs/repeat")
    parser.add_argument("--only", nargs="+", help="run names to repeat")
    parser.add_argument("--dry-run", action="store_true")
    a = parser.parse_args()
    base = Path(a.from_dir)
    configs = {p.parent.name: json.loads(p.read_text()) for p in sorted(base.glob("*/config.json"))}
    if not configs:
        raise FileNotFoundError(f"No released runs at {base}")
    completed = set()

    def repeat(label):
        if label in completed:
            return
        c = configs[label]
        cmd = [sys.executable, "-m", "pilot", "train", "--out", str(Path(a.out) / label)]
        for k in (
            "method",
            "level",
            "envs",
            "steps",
            "seed",
            "check",
            "lr",
            "model_params",
            "controller_params",
            "aim",
            "lag_ms",
        ):
            if c.get(k) is not None:
                cmd.extend(["--" + k.replace("_", "-"), str(c[k])])
        if c.get("init"):
            parent = Path(c["init"]).parent.name
            repeat(parent)
            cmd.extend(["--init", str(Path(a.out) / parent / "best.npz")])
        print(" ".join(cmd), flush=True)
        if not a.dry_run:
            subprocess.run(cmd, check=True)
        completed.add(label)

    for label in a.only or list(configs):
        repeat(label)


if __name__ == "__main__":
    main()
