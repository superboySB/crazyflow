"""Audit short training selection, matched starts and paired outcomes across three seeds."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.room_suite import ROOT, STATIC
from scripts.short_routes import BEND_M, selected, summary
from scripts.summarize_room import POLICIES, check, compare, compute, digest, fingerprint, read

REFERENCES = {"jepa": "band", "bc": "band-bc"}
# room_text.py writes a fresh PyTorch archive. All 199 benchmark vectors were
# checked against the original cache with torch.equal before admitting its digest.
RESTORED_EVAL_SHA = "d0995db32050a78d4ffb90d130921471ba55035d6b8c04f035108f1c9cd7ac37"


def distribution(rows):
    mesh = [r for r in rows if "direct_blocked" in r]
    fields = ("distance_m", "length_m", "yaw_travel_deg", "initial_offset_deg", "longest_outside")
    report = {
        "episodes": len(rows),
        "scenes": len({r["scene"] for r in rows}),
        "frames": sum(r["frames"] for r in rows),
        "median_p90_max": {
            k: np.percentile([e[k] for e in rows], [50, 90, 100]).round(4).tolist() for k in fields
        },
        "lateral_25cm": sum(e["lateral_m"] >= BEND_M for e in rows),
        "in_hfov": sum(e["initial_in_hfov"] for e in rows),
        "in_image": sum(e["projected"] for e in rows),
        "mesh_episodes": len(mesh),
        "mesh_scenes": len({r["scene"] for r in mesh}),
        "mesh_valid": sum(r["endpoints_legal"] and r["path_legal"] for r in mesh),
        "mesh_detour": sum(
            r["direct_blocked"] and r["endpoints_legal"] and r["path_legal"] for r in mesh
        ),
    }
    if "clear_ray" in rows[0]:
        report["in_image_and_clear"] = sum(e["clear_ray"] and e["projected"] for e in rows)
        report["detour_in_image_and_clear"] = sum(
            e["direct_blocked"] and e["path_legal"] and e["projected"] and e["clear_ray"]
            for e in mesh
        )
    return report


def audit_geometry(data):
    rows = data["episodes"]
    check(len(rows) == 2460 and summary(rows) == data["summary"], "Training split mismatch")
    check(all(selected(r) == r["keep"] for r in rows), "Changed filter")
    check(all("clear_ray" in r for r in rows), "Incomplete 3DGS visibility audit")
    check(sum("direct_blocked" in r for r in rows) == 272, "Missing demonstration meshes")
    return {
        "selection": data["summary"],
        "all": distribution(rows),
        "short": distribution([e for e in rows if e["keep"]]),
        "excluded_by_limit": {
            **{k: sum(e[k] > v for e in rows) for k, v in data["summary"]["limits"].items()},
            "initial_outside": sum(not e["initial_in_hfov"] for e in rows),
        },
    }


def collect(root, method, reference, published=None):
    records, protocol, training = {}, reference["protocol"], {}

    def clean(d):
        excluded = {"policies", "checkpoint_sha256", "waypoint_services", "shards"}
        return {k: v for k, v in d.items() if k not in excluded}

    for group, seeds in (("first", [1]), ("rest", [0, 2])):
        path = root / "eval" / method / group
        cfg = read(path / "summary.json")["protocol"]
        policies = [POLICIES[i] for i in seeds]
        check(cfg["policies"] == policies, "Missing seed")
        for seed, key in zip(seeds, policies, strict=True):
            if published is not None:
                selection = published["training"][key]
                config = selection["config"]
                choice = selection["chosen"]
                scores = selection["selection"]
            else:
                base = root / "upper" / method / f"wp-{seed}"
                config = read(base / "config.json")
                choice = read(base / "selected.json")
                history = [
                    json.loads(line) for line in (base / "metrics.jsonl").read_text().splitlines()
                ]
                check([row["epoch"] for row in history] == list(range(1, 9)), "Missing epoch")
                scores = [r["val"]["selection"] for r in history]
            service = cfg["waypoint_services"][key].copy()
            ckpt = service.pop("checkpoint_sha256")
            check(ckpt == cfg["checkpoint_sha256"][key], "Service mismatch")
            epoch = service.pop("epoch")
            expected = protocol["waypoint_services"][key].copy()
            expected.pop("checkpoint_sha256")
            expected.pop("epoch")
            text_sha = service["text_sha256"]
            check(text_sha == service["mirror_sha256"], "Different text caches")
            expected.update(text_sha256=text_sha, mirror_sha256=text_sha)
            check(service == expected, "Unmatched service")
            training[key] = {
                "config": config,
                "selection": scores,
                "chosen": choice,
                "epoch": epoch,
                "checkpoint_sha256": ckpt,
                "text_sha256": text_sha,
            }
        check(clean(cfg) == clean(protocol), "Changed evaluation protocol")
        with (path / "episode_results.jsonl").open() as f:
            for line in f:
                r = json.loads(line)
                key = r["scene"], r["episode"], r["policy"]
                stop, ok = r["termination"], r["metrics"]["success"]
                check(
                    key not in records
                    and key[-1] in policies
                    and 0 <= r["steps"] <= 100
                    and r["mode"] == "state_dynamics"
                    and (not ok or stop == "model_stop"),
                    "Flight data",
                )
                label = "S" if ok else {"model_stop": "F", "collision": "C", "max_steps": "T"}[stop]
                initial = fingerprint([r["instruction"], r["poses"][0], r["seed"], r["floor_y_m"]])
                records[key] = (initial, label, r["metrics"]["spl"], r["steps"])
    keys = sorted(records)
    tasks = sorted({t[:2] for t in keys})
    check(keys == [(*t, k) for t in tasks for k in POLICIES], "Unpaired task")
    return {
        "starts": fingerprint([records[k][0] for k in keys]),
        "tasks": fingerprint(tasks),
        "reference_protocol": fingerprint(protocol),
        "training": training,
        "outcomes": "".join(records[k][1] for k in keys),
        "spl": [records[k][2] for k in keys],
        "steps": [records[k][3] for k in keys],
    }


def verify(report, room, assets):
    config = None
    text_digests = set()
    pairing = room["pairing"]
    for method, trial in REFERENCES.items():
        run = report["runs"][trial]
        protocol = room["runs"][trial]["protocol"]
        check(
            run["reference_protocol"] == fingerprint(protocol)
            and protocol["tof_sha256"] == digest(ROOT / "assets/tof" / (STATIC + ".pt")),
            "ToF or protocol",
        )
        check(
            run["starts"] == pairing["starts"] and run["tasks"] == fingerprint(pairing["tasks"]),
            "Starts",
        )
        for seed, label in enumerate(POLICIES):
            row = run["training"][label]
            text_digests.add(row["text_sha256"])
            check(
                row["text_sha256"]
                in {protocol["waypoint_services"][label]["text_sha256"], RESTORED_EVAL_SHA},
                "Use the exact benchmark language cache restored by room_text.py",
            )
            path = assets / method / f"wp-{seed}"
            selected_model = read(path / "selected.json")
            val = row["chosen"]["val"]
            check(
                val["episodes"] == 140
                and val["frames"] == 5614
                and len(row["selection"]) == 8
                and np.argmin(row["selection"]) + 1
                == row["epoch"]
                == row["chosen"]["epoch"]
                == selected_model["epoch"]
                and abs(min(row["selection"]) - val["selection"]) < 1e-5
                and selected_model["val_selection_m"] == val["selection"]
                and seed == selected_model["seed"] == row["chosen"]["seed"]
                and selected_model["sha256"] == row["checkpoint_sha256"] == digest(path / "best.pt")
                and selected_model["training_sha256"] == row["chosen"]["sha256"],
                "Checkpoint selection",
            )
            cfg = row["config"].copy()
            check(
                cfg.pop("seed") == seed
                and cfg.pop("kind") == "metric_" + method
                and cfg["short_routes"] == report["geometry"]["selection"],
                "Training split",
            )
            if config is None:
                config = cfg
            check(config == cfg, "Unmatched training config")
    check(len(text_digests) == 1, "Mixed language cache versions")
    stats = compute({"pairing": pairing, "runs": report["runs"]})
    ids = np.repeat([t[0] for t in pairing["tasks"]], 3)
    design = (np.unique(ids)[:, None] == ids).astype(float)
    weights = np.random.default_rng(231).multinomial(45, np.ones(45) / 45, 10000).astype(float)
    for label in REFERENCES.values():
        new = np.array(list(report["runs"][label]["outcomes"]))
        old = np.array(list(room["runs"][label]["outcomes"]))
        stats["comparisons"][label + " short vs full"] = {
            "success": compare(new == "S", old == "S", design, weights)
        }
        steps = report["runs"][label]["steps"]
        check(len(steps) == 471 and min(steps) >= 0 and max(steps) <= 100, "Step counts")
        stats["trials"][label]["steps"] = sum(steps)
    return stats


def main(args):
    room = read(ROOT / "reports/room.json")
    if args.verify:
        report = read(args.verify)
        if args.geometry:
            check(audit_geometry(read(args.geometry)) == report["geometry"], "Geometry mismatch")
        check(verify(report, room, args.assets) == report["statistics"], "Statistics mismatch")
    else:
        existing = read(ROOT / "reports/short.json") if args.published else None
        geometry = (
            existing["geometry"]
            if existing
            else audit_geometry(read(args.geometry or args.root / "geometry.json"))
        )
        report = {
            "geometry": geometry,
            "runs": {
                trial: collect(
                    args.root,
                    method,
                    room["runs"][trial],
                    existing["runs"][trial] if existing else None,
                )
                for method, trial in REFERENCES.items()
            },
        }
        report["statistics"] = verify(report, room, args.assets)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["geometry"])
    print(report["statistics"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("/nav/runs/dec21/short"))
    p.add_argument("--assets", type=Path, default=ROOT / "assets/short")
    p.add_argument("--output", type=Path, default=Path("/nav/runs/short.json"))
    p.add_argument("--geometry", type=Path)
    p.add_argument(
        "--published", action="store_true", help="Attach release selection metadata to new flights"
    )
    p.add_argument("--verify", type=Path, nargs="?", const=ROOT / "reports/short.json")
    main(p.parse_args())
