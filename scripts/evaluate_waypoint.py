"""Evaluate RGB + language waypoint policies with or without a four-direction ToF planner.

Use --policy wp-0=URL or wp-shuffle-0=URL for direct control. The ToF
variants wp-tof-0, wp-brake-0 (braking only) and wp-net-0 (network only)
require --tof-checkpoint. All share DIR/wp-0/selected.json when running
with --checkpoints DIR. The final number is the training seed. For --ensemble, ID 3 identifies the mean of seeds 0..2.
Requests always use binary RGB. Merge reads the saved bindings without a server.
"""

import hashlib
import json
import re
from pathlib import Path

from scale_nav.waypoint_client import WaypointClient, vector
from scripts import evaluate_full as ev


def policy_spec(name):
    match = re.fullmatch(r"wp(?:-(tof|brake|net|shuffle))?-([0-9]+)", name)
    if not match:
        raise ValueError(f"Expected wp[-tof|-net|-brake|-shuffle]-SEED, got {name}")
    return ("tof" if match[1] in ("tof", "net", "brake") else "direct"), int(match[2])


def make_sensor(camera):
    from scale_nav.tof import ToFSensor

    return ToFSensor(camera)


def check_bindings(args, config):
    """Check live service identities or saved shard identities against local selections."""
    if config.get("range_geometry", "splat") != getattr(args, "range_geometry", "splat"):
        raise ValueError("Range geometry differs from saved run")
    if bool(config.get("approach_stop")) != getattr(args, "approach_stop", False):
        raise ValueError("Mismatched approach STOP")
    if bool(config.get("surface_proxy")) != getattr(args, "surface_proxy", False):
        raise ValueError("Mismatched ToF calibration")
    if bool(config.get("braking_band")) != getattr(args, "braking_band", False):
        raise ValueError("Mismatched braking band")
    bindings = config.get("waypoint_services", {})
    if sorted(bindings) != config["policies"]:
        raise ValueError("Missing waypoint service bindings")
    tof_sha = config["tof_sha256"]
    if args.tof_checkpoint and tof_sha is not None:
        with args.tof_checkpoint.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != tof_sha:
                raise ValueError("ToF checkpoint mismatch")
    if bool(config.get("sensor_noise", False)) != getattr(args, "sensor_noise", False):
        raise ValueError("Mismatched noise experiment")
    shared = {}
    for name, service in bindings.items():
        planner, seed = policy_spec(name)
        sha = service["checkpoint_sha256"]
        epoch = service["epoch"]
        expected = {
            "kind": name,
            "planner": planner,
            "seed": seed,
            "text_split": "benchmark",
            "tof_sha256": tof_sha if planner == "tof" else None,
        }
        if (
            not re.fullmatch("[0-9a-f]{64}", sha)
            or (planner == "tof" and not re.fullmatch("[0-9a-f]{64}", tof_sha or ""))
            or any(service[k] != v for k, v in expected.items())
            or config["checkpoint_sha256"][name] != sha
            or shared.setdefault(seed, (sha, epoch)) != (sha, epoch)
        ):
            raise ValueError(f"Unexpected waypoint service for {name}")
        if "member_sha256" in service:
            members = service["member_sha256"]
            if (
                seed != 3
                or epoch != 0
                or len(members) != 3
                or len(set(members)) != 3
                or hashlib.sha256("".join(members).encode()).hexdigest() != sha
            ):
                raise ValueError("Invalid ensemble identity")
            if args.checkpoints:
                for index, checksum in enumerate(members):
                    selected = json.loads(
                        (args.checkpoints / f"wp-{index}" / "selected.json").read_bytes()
                    )
                    if (selected["sha256"], selected["seed"]) != (checksum, index):
                        raise ValueError("Checkpoint does not match ensemble member")
        elif args.checkpoints:
            selected = json.loads((args.checkpoints / f"wp-{seed}" / "selected.json").read_bytes())
            if (selected["sha256"], selected["epoch"], selected["seed"]) != (sha, epoch, seed):
                raise ValueError(f"Waypoint checkpoint mismatch for {name}")


def run(args, folder, tasks, videos):
    urls = ev.policy_urls(args.policy)
    config = ev.base_config(args, urls)
    clients, bindings = {}, {}
    fields = ("kind", "planner", "text_split", "seed", "epoch", "checkpoint_sha256", "tof_sha256")
    tof_sha = None
    for name, url in urls.items():
        planner, _ = policy_spec(name)
        if planner == "tof" and not args.tof_checkpoint:
            raise ValueError("A ToF policy requires --tof-checkpoint")
        client = WaypointClient(url, planner, args.stop_threshold, args.stop_confirmations)
        if getattr(args, "approach_stop", False):
            if planner != "tof":
                raise ValueError("Approach STOP requires ToF")
            client.approach = True
            config["approach_stop"] = True
        if getattr(args, "surface_proxy", False):
            if planner != "tof" or args.range_geometry != "clearance":
                raise ValueError("Calibration requires measured centre clearance")
            client.proxy = True
            config["surface_proxy"] = True
        if getattr(args, "braking_band", False):
            if planner != "tof" or args.range_geometry != "clearance" or client.proxy:
                raise ValueError("Braking band requires unmodified centre clearance")
            client.band = True
            config["braking_band"] = True
        if args.sensor_noise:
            if planner != "tof":
                raise ValueError("Noise stress requires the four-view planner")
            client.noise = True
            config["sensor_noise"] = True
        health = ev.service_health(name, client)
        if not health.get("ok", True) or not set(fields).issubset(health):
            raise ValueError(f"Incomplete waypoint service metadata for {name}")
        clients[name] = client
        bindings[name] = {field: health[field] for field in fields}
        for key in (
            "shuffle",
            "member_sha256",
            "upper",
            "text_sha256",
            "reactive",
            "carry_waypoint",
            "compass",
            "dual",
            "centered",
            "mirror_sha256",
            "tracker",
            "controller",
        ):
            if key in health:
                bindings[name][key] = health[key]
        if planner == "tof":
            tof_sha = health["tof_sha256"]
    config.update(
        waypoint_services=bindings,
        tof_sha256=tof_sha,
        checkpoint_sha256={name: b["checkpoint_sha256"] for name, b in bindings.items()},
    )
    geometry = getattr(args, "range_geometry", "splat")
    if geometry != "splat":
        config["range_geometry"] = geometry
    check_bindings(args, config)

    def build(camera, mesh):
        if geometry == "clearance":
            from scale_nav.clearance import ClearanceSensor

            return ClearanceSensor(mesh)
        if geometry == "near-field":
            from scale_nav.clearance import NearFieldSensor

            return NearFieldSensor(mesh, make_sensor(camera))
        return make_sensor(camera)

    return ev.run_records(args, tasks, videos, folder, urls, clients, config, build)


def check_commands(config, rows):
    for row in rows:
        use_tof = config["waypoint_services"][row["policy"]]["planner"] == "tof"
        for command in row["commands"]:
            vector(command["waypoint"], 2)
            vector(command["base"], 3)
            if use_tof != ("tof_min_m" in command):
                raise ValueError("Planner and sensor summary disagree")
            if use_tof and (vector(command["tof_min_m"], 4) < 0).any():
                raise ValueError("Negative ToF range")


def main(argv=None):
    parser = ev.common_parser(__doc__)
    parser.add_argument(
        "--tof-checkpoint", type=Path, help="Hash the ToF weights without loading them"
    )
    parser.add_argument(
        "--sensor-noise",
        action="store_true",
        help="Fixed paired ToF dropout and odometry drift stress",
    )
    parser.add_argument(
        "--range-geometry", choices=("splat", "clearance", "near-field"), default="splat"
    )
    parser.add_argument("--surface-proxy", action="store_true")
    parser.add_argument("--braking-band", action="store_true")
    parser.add_argument("--approach-stop", action="store_true")
    args = parser.parse_args(argv)
    ev.validate_args(parser, args)
    tasks, videos = ev.tasks_for_run(args)
    folder = ev.output_folder(args)
    if args.merge:
        config, rows = ev.merge(args, tasks)
        check_bindings(args, config)
    else:
        config, rows = run(args, folder, tasks, videos)
    check_commands(config, rows)
    ev.finish(args, folder, tasks, config, rows)


if __name__ == "__main__":
    main()
