"""Serve one frozen upper model family and fly matched ToF and direct detours."""

import argparse
import json
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.room_suite import ROOT, STATIC

# Keep the original flight names. Seed 1 was run first, without a numeric suffix.
GROUPS = {
    "short-jepa": ("short/jepa", "short"),
    "short-bc": ("short/bc", "bc"),
    "full-jepa": ("metric-siglip", "full"),
    "full-bc": ("sig-bc", "fullbc"),
}
RUN = Path("/nav/runs/detours")


def verify_group(folder, port, seeds):
    """Reject a previous group's services if the caller reused its three ports."""
    from scale_nav.waypoint_client import WaypointClient
    from scripts.evaluate_full import service_health

    for seed in seeds:
        selected = json.loads((folder / f"wp-{seed}/selected.json").read_bytes())
        client = WaypointClient(f"http://127.0.0.1:{port + seed}", "tof")
        info = service_health(f"wp-net-{seed}", client)
        if info["seed"] != seed or info["checkpoint_sha256"] != selected["sha256"]:
            raise ValueError(f"Port {port + seed} must serve {folder}/wp-{seed}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("serve", "fly"))
    p.add_argument("group", choices=GROUPS)
    p.add_argument("--port", type=int, default=24900, help="First of three consecutive ports")
    p.add_argument("--jobs", type=int, default=1, help="Parallel scene shards for fly")
    p.add_argument("--demo", action="store_true", help="Fly five short-jepa seed 0 pairs")
    p.add_argument("--dry-run", action="store_true", help="Print commands without loading models")
    a = p.parse_args()
    if not 1024 <= a.port <= 65533:
        p.error("Use a starting port between 1024 and 65533")
    if a.demo and (a.stage, a.group) != ("fly", "short-jepa"):
        p.error("--demo requires fly short-jepa")
    if not 1 <= a.jobs <= 8 or (a.stage == "serve" and a.jobs != 1):
        p.error("Use --jobs 1..8 with fly only")

    assets, prefix = GROUPS[a.group]
    folder = ROOT / "assets" / assets

    def run(script, *args):
        cmd = [sys.executable, "-u", str(ROOT / "scripts" / script), *map(str, args)]
        print(shlex.join(cmd), flush=True)
        if not a.dry_run:
            subprocess.run(cmd, check=True)

    if a.stage == "serve":
        text = "/nav/runs/dec20/poses/eval-siglip.pt"
        run(
            "serve_metric.py",
            "--checkpoints",
            folder,
            "--tof-checkpoint",
            ROOT / "assets/tof" / (STATIC + ".pt"),
            "--models",
            "/nav/models",
            "--text",
            text,
            "--mirrored",
            text,
            "--controller",
            "transition",
            "--tracker",
            "copy",
            "--cuda-graph",
            "--seeds",
            0,
            1,
            2,
            "--port",
            a.port,
        )
        return

    seeds = [0] if a.demo else [0, 1, 2]
    if not a.dry_run:
        verify_group(folder, a.port, seeds)
    out = RUN / "flights" if a.demo else RUN / "repro" / a.group
    flags = ["--demo"] if a.demo else []
    for seed in seeds:
        name = prefix if seed == 1 else f"{prefix}{seed}"
        for suffix in ("", "-direct"):
            flags += ["--policy", f"{name}{suffix}={a.port + seed}"]

    def fly(i):
        run("fly_detours.py", "--output", out, "--shards", a.jobs, "--shard", i, *flags)

    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        list(pool.map(fly, range(a.jobs)))


if __name__ == "__main__":
    main()
