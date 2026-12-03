#!/usr/bin/env python3
"""Serve local training events in a separate CPU container."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMAGE = os.environ.get("CRAZYFLOW_IMAGE", "crazyflow:dani-crazyrl")
LABEL = "crazyflow.tensorboard"


def main() -> None:
    """Start or stop this checkout's TensorBoard service on a local port."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logdir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--port", type=int, default=6007)
    parser.add_argument("--stop", action="store_true")
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("port must be between 1024 and 65535")
    name = f"crazyflow-tensorboard-{args.port}"
    found = subprocess.run(["docker", "inspect", name], capture_output=True, text=True, check=False)
    existing = json.loads(found.stdout)[0] if found.returncode == 0 else None
    if existing and existing["Config"].get("Labels", {}).get(LABEL) != str(ROOT):
        raise SystemExit(f"Container {name} belongs to another service; choose another port")
    if args.stop:
        if existing:
            subprocess.run(["docker", "rm", "-f", name], check=True)
        return
    logdir = args.logdir.resolve()
    outputs = ROOT / "outputs"
    bundled = [
        ROOT / "assets/trained_policies/appo/tensorboard",
        ROOT / "assets/trained_policies/crazyflow/tensorboard",
        ROOT / "assets/trained_policies/baseline/tensorboard",
    ]
    if logdir.is_relative_to(outputs):
        logdir.mkdir(parents=True, exist_ok=True)
    elif not logdir.is_dir() or not any(logdir.is_relative_to(path) for path in bundled):
        parser.error("logdir must be under outputs/ or a bundled policy tensorboard/")
    if existing:
        mounted = {m["Destination"]: m["Source"] for m in existing["Mounts"]}
        if mounted.get("/logs") != str(logdir):
            raise SystemExit("Port already serves another log directory; use --stop first")
        if not existing["State"]["Running"]:
            subprocess.run(["docker", "start", name], check=True)
    else:
        command = [
            "docker",
            "run",
            "--detach",
            "--init",
            "--name",
            name,
            "--label",
            f"{LABEL}={ROOT}",
            "--restart",
            "unless-stopped",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "--publish",
            f"127.0.0.1:{args.port}:6006",
            "--volume",
            f"{logdir}:/logs:ro",
            "--entrypoint",
            "python",
            IMAGE,
            "-m",
            "tensorboard.main",
            "--logdir",
            "/logs",
            "--host",
            "0.0.0.0",
            "--port",
            "6006",
            "--reload_interval",
            "10",
            "--load_fast",
            "false",
        ]
        subprocess.run(command, check=True)
    print(f"TensorBoard: http://localhost:{args.port}")
    print(f"Events: {logdir}")


if __name__ == "__main__":
    main()
