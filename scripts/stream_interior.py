"""Stream only verified InteriorGS files between two data-volume containers via SSH."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["send", "receive"])
    p.add_argument("root", type=Path)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--skip", type=Path)
    args = p.parse_args()
    root = args.root
    manifest = root / "inputs.json"
    if args.mode == "send":
        out = sys.stdout.buffer
        records = json.loads(manifest.read_text())
        skip = set(args.skip.read_text().splitlines()) if args.skip else set()
        records = [item for item in records[args.shard :: args.shards] if item["dest"] not in skip]
        out.write(json.dumps(records).encode() + b"\n")
        out.flush()
        pending = {item["dest"]: item for item in records}
        while pending:
            for rel in list(pending):
                source = root / rel
                if not source.is_file():
                    continue
                data = source.read_bytes()
                if hashlib.sha256(data).hexdigest() != pending[rel]["sha256"]:
                    raise ValueError(rel)
                out.write(rel.encode() + b"\n")
                out.write(data)
                out.flush()
                del pending[rel]
            time.sleep(2)
    else:
        root.mkdir(parents=True, exist_ok=True)
        inp = sys.stdin.buffer
        records = json.loads(inp.readline())
        (root / f"stream-{args.shard}.json").write_text(json.dumps(records, indent=2) + "\n")
        pending = {item["dest"]: item for item in records}
        while pending:
            rel = inp.readline().decode().strip()
            if not rel:
                raise EOFError(f"{len(pending)} left")
            item = pending.pop(rel)
            path = (root / rel).resolve()
            if not path.is_relative_to(root.resolve()):
                raise ValueError("invalid name")
            data = inp.read(item["bytes"])
            if hashlib.sha256(data).hexdigest() != item["sha256"]:
                raise ValueError(rel)
            if (
                not path.is_file()
                or hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]
            ):
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(f".{args.shard}.incoming")
                tmp.write_bytes(data)
                tmp.replace(path)
            print(len(records) - len(pending), rel, flush=True)


if __name__ == "__main__":
    main()
