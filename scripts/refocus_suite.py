"""Serve validation-selected checkpoints and reproduce named, paired waypoint ablations."""

import argparse
import re
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scale_nav.reacquire import MODES
from scale_nav.refocus import RULES
from scripts.room_suite import ROOT, STATIC
from scripts.summarize_room import check, digest, read


def bindings(labels, first):
    specs = []
    for opt in labels:
        name, sep, rule = opt.partition("=")
        check(
            sep and re.fullmatch("[a-zA-Z][a-zA-Z0-9-]*", name) and rule in (*RULES, *MODES),
            f"Invalid trial {opt}",
        )
        specs.append((name, rule))
    check(len({name for name, _ in specs}) == len(specs) > 0, "Missing or duplicate labels")
    check(1024 <= first and first + 3 * len(specs) <= 65536, "Invalid port range")
    return [
        (f"{name}{seed}", rule, seed, first + seed * len(specs) + idx)
        for seed in range(3)
        for idx, (name, rule) in enumerate(specs)
    ]


def check_ports(folder, services):
    from scale_nav.waypoint_client import WaypointClient
    from scripts.evaluate_full import service_health

    selected = {}
    for label, rule, seed, port in services:
        if seed not in selected:
            model = folder / f"wp-{seed}"
            selected[seed] = digest(model / "best.pt")
            check(read(model / "selected.json")["sha256"] == selected[seed], "Invalid deployment")
        info = service_health(label, WaypointClient(f"http://127.0.0.1:{port}", "tof"))
        check(
            info["seed"] == seed
            and info["checkpoint_sha256"] == selected[seed]
            and info["fusion"] == rule
            and info.get("reacquire", False) == (rule in MODES),
            f"Unexpected model/waypoint rule at {port}",
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("serve", "fly"))
    p.add_argument("--checkpoints", type=Path, required=True, help="Parent of wp-{0,1,2}")
    p.add_argument(
        "--trials",
        nargs="+",
        required=True,
        help="Each entry is a result prefix and a fusion rule, e.g. gsj=slide",
    )
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--standard", action="store_true")
    modes.add_argument("--resampled", action="store_true")
    modes.add_argument(
        "--pilot", action="store_true", help="Run only seed zero, outside the matched panels"
    )
    p.add_argument("--port", type=int, default=25300)
    p.add_argument("--jobs", type=int, choices=range(1, 9), default=1)
    p.add_argument("--root", type=Path, default=Path("/nav/runs/refocus/replay"))
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    services = bindings(a.trials, a.port)
    if a.pilot:
        services = [s for s in services if s[2] == 0]

    def run(file, *args):
        cmd = [sys.executable, "-u", str(ROOT / "scripts" / file), *map(str, args)]
        print(shlex.join(cmd), flush=True)
        if not a.dry_run:
            subprocess.run(cmd, check=True)

    if a.stage == "serve":
        text = Path("/nav/runs/dec20/poses/eval-siglip.pt")
        run(
            "serve_metric.py",
            "--models",
            "/nav/models",
            "--checkpoints",
            a.checkpoints,
            "--tof-checkpoint",
            ROOT / "assets/tof" / (STATIC + ".pt"),
            "--controller",
            "transition",
            "--text",
            text,
            "--mirrored",
            text,
            "--tracker",
            "copy",
            "--cuda-graph",
            "--port",
            a.port,
            "--seeds",
            *sorted({s[2] for s in services}),
            "--fusion",
            *(rule for _, rule, seed, _ in services if seed == 0),
        )
        return
    if not a.dry_run:
        check_ports(a.checkpoints, services)
    name = "-".join(tag[:-1] for tag, _, seed, _ in services if seed == 0)
    split = "standard" if a.standard else ("resampled" if a.resampled else "detours")
    folder = a.root / ("pilot" if a.pilot else split) / name
    flags = ["--standard"] if a.standard else []
    if a.resampled:
        flags += ["--cases", ROOT / "assets/detours/resampled.json"]
    for tag, _, _, port in services:
        flags += ["--policy", f"{tag}={port}"]

    def fly(i):
        run("fly_detours.py", "--output", folder, "--shard", i, "--shards", a.jobs, *flags)

    with ThreadPoolExecutor(a.jobs) as pool:
        list(pool.map(fly, range(a.jobs)))


if __name__ == "__main__":
    main()
